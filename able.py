"""
ABLE Global Surrogate Model Generator

An approach for generating global surrogate models using adversarial examples
to capture decision boundaries across the entire feature space. Uses ABLE's
adversarial bracketing technique to create high-fidelity global surrogates.

"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os
import argparse
import copy
from torch.autograd import Variable
from sklearn.linear_model import LogisticRegression

# Additional imports for MLP surrogate
from sklearn.preprocessing import StandardScaler as SKStandardScaler
from sklearn.base import BaseEstimator, ClassifierMixin

# ART (Adversarial Robustness Toolbox)
from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import ProjectedGradientDescent, FastGradientMethod, HopSkipJump

# Local modules
from datasets import load_dataset
from models import create_and_train_model

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)





###############################################################################
# ET DEEPFOOL IMPLEMENTATION
###############################################################################
def deepfool_et_tabular(data, net, target_class, overshoot=0.02, min_confidence=60, max_iter=50, device='cpu', debug=False):
    """
    Custom ET DeepFool implementation for tabular data with targeted adversarial attacks.
    
    This is the ET (Enhanced Targeted) DeepFool implementation specifically designed for tabular data,
    not the standard ART DeepFool. It focuses on generating minimal perturbations while maintaining
    high confidence in the target class.
    
    :param data: Input tabular data of size (1, num_features)
    :param net: network (input: tabular data, output: values of activation **BEFORE** softmax).
    :param target_class: target class that the data should be misclassified as
    :param overshoot: used as a termination criterion to prevent vanishing updates (default = 0.02).
    :param min_confidence: minimum amount of confidence for ET Deepfool (default = 60)
    :param max_iter: maximum number of iterations
    :param device: device to run on ('cpu' or 'cuda')
    :return: minimal perturbation, number of iterations, original label, final label, perturbed data, confidence scores
    """
    
    # Ensure data is on the correct device
    if isinstance(data, np.ndarray):
        data = torch.FloatTensor(data).to(device)
    else:
        data = data.to(device)
    
    # Get original prediction (always use eval mode for initial prediction)
    with torch.no_grad():
        net.eval()
        f_output = net.forward(data)
        # Handle different output formats (tensor, list, tuple)
        if isinstance(f_output, (list, tuple)):
            f_output = f_output[0]
        f_data = f_output.data.cpu().numpy().flatten()
    I = (np.array(f_data)).flatten().argsort()[::-1]
    original_label = I[0]
    
    # If already classified as target, return original data
    if original_label == target_class:
        if debug:
            print(f"Debug ET DeepFool: Already classified as target (orig={original_label}, target={target_class})")
        return np.zeros_like(data.cpu().numpy()), 0, original_label, target_class, data.cpu().numpy(), f_data[target_class]
    
    input_shape = data.cpu().numpy().shape
    pert_data = copy.deepcopy(data)
    w = np.zeros(input_shape)
    r_tot = np.zeros(input_shape)
    
    loop_i = 0
    
    x = Variable(pert_data, requires_grad=True)
    
    # Check if model is TabNet (has BatchNorm issues with batch_size=1)
    is_tabnet = (hasattr(net, 'encoder') or 
                 'TabNet' in str(type(net)) or 
                 hasattr(net, 'cat_emb_dim') or
                 'tabnet' in str(type(net)).lower())
    if is_tabnet:
        # Keep TabNet in eval mode to avoid BatchNorm issues with single samples
        net.eval()
        if debug:
            print(f"Debug ET DeepFool: TabNet detected - using eval mode to avoid BatchNorm issues")
    else:
        net.train()  # Set to train mode for gradient computation
    
    fs_raw = net.forward(x)
    # Handle different output formats (tensor, list, tuple)
    if isinstance(fs_raw, (list, tuple)):
        fs = fs_raw[0]
    else:
        fs = fs_raw
    k_i = original_label
    confidence = 0
    
    if debug:
        mode_str = "eval (TabNet)" if is_tabnet else "train"
        print(f"Debug ET DeepFool: Starting optimization loop - orig={original_label}, target={target_class}, min_conf={min_confidence}, mode={mode_str}")
    
    while (k_i != target_class or confidence < min_confidence) and loop_i < max_iter:
        
        # Clear gradients
        if x.grad is not None:
            x.grad.zero_()
        
        # Compute gradient w.r.t. CURRENT predicted class (not original)
        fs[0, k_i].backward(retain_graph=True)
        grad_current = x.grad.data.cpu().numpy().copy()
        
        # Clear gradients manually (modern PyTorch approach)
        x.grad.data.zero_()
        
        # Compute gradient w.r.t. target class  
        fs[0, target_class].backward(retain_graph=True)
        grad_target = x.grad.data.cpu().numpy().copy()
        
        # Debug: Check if gradients are computed properly
        if debug and loop_i == 0:
            grad_norm_current = np.linalg.norm(grad_current.flatten())
            grad_norm_target = np.linalg.norm(grad_target.flatten())
            print(f"Debug ET DeepFool: Gradient norms - current: {grad_norm_current:.6f}, target: {grad_norm_target:.6f}")
        
        # Compute optimal perturbation direction (following original ET DeepFool)
        w_k = grad_target - grad_current
        f_k = (fs[0, target_class] - fs[0, k_i]).data.cpu().numpy()
        
        # Avoid division by zero
        w_k_norm = np.linalg.norm(w_k.flatten())
        if w_k_norm == 0:
            if debug:
                print(f"Debug ET DeepFool: Zero gradient norm at iteration {loop_i} (current={k_i}, target={target_class})")
            break
            
        pert_k = abs(f_k) / w_k_norm
        
        # Compute minimal perturbation (following original)
        w = (pert_k + 1e-4) * w_k / w_k_norm
        
        r_i = (1 + overshoot) * w
        r_tot = np.float32(r_tot + r_i)
        
        # Apply total perturbation to original data (following original)
        pert_data = data + (1 + overshoot) * torch.from_numpy(r_tot).to(device)
        
        # Create new Variable for next iteration (following original)
        x = Variable(pert_data, requires_grad=True)
        
        # Ensure TabNet stays in eval mode throughout optimization
        if is_tabnet:
            net.eval()
        
        fs_raw = net.forward(x)
        # Handle different output formats (tensor, list, tuple)
        if isinstance(fs_raw, (list, tuple)):
            fs = fs_raw[0]
        else:
            fs = fs_raw
        k_i = np.argmax(fs.data.cpu().numpy().flatten())
        
        # Calculate confidence for target class
        confidence = torch.nn.functional.softmax(fs, dim=1)[0, target_class].item() * 100
        
        if debug and (loop_i % 5 == 0 or loop_i < 3):  # Print progress occasionally
            print(f"Debug ET DeepFool: Iter {loop_i}: k_i={k_i}, target={target_class}, conf={confidence:.1f}%")
        
        loop_i += 1
    
    if debug:
        print(f"Debug ET DeepFool: Optimization finished - iterations={loop_i}, final_label={k_i}, confidence={confidence:.1f}%")
    
    # Final perturbation (following original ET DeepFool)
    r_tot = (1 + overshoot) * r_tot
    
    # Calculate final confidences
    with torch.no_grad():
        net.eval()  # Always use eval mode for final evaluation
        final_output_raw = net.forward(pert_data)
        # Handle different output formats (tensor, list, tuple)
        if isinstance(final_output_raw, (list, tuple)):
            final_output = final_output_raw[0]
        else:
            final_output = final_output_raw
        confidence_target = torch.nn.functional.softmax(final_output, dim=1)[0, target_class].item()
        confidence_orig = torch.nn.functional.softmax(final_output, dim=1)[0, original_label].item()
    
    return r_tot, loop_i, original_label, k_i, pert_data.cpu().numpy(), confidence_target

def et_deepfool_attack(classifier, x_in, target_class=None, max_iter=50, device='auto', min_confidence=60):
    """
    Convenience wrapper for custom ET DeepFool tabular attack.
    
    :param classifier: ART classifier
    :param x_in: Input data
    :param target_class: Target class (if None, uses untargeted attack)
    :param max_iter: Maximum iterations
    :param device: Device to use ('auto', 'cuda', or 'cpu')
    :return: Adversarial example or None if attack fails
    """
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    try:
        # Extract the PyTorch model from ART classifier
        if hasattr(classifier, '_model'):
            torch_model = classifier._model
        elif hasattr(classifier, 'model'):
            torch_model = classifier.model
        else:
            print("ET DeepFool: Cannot extract PyTorch model from classifier")
            return None
        
        # Ensure model is on correct device
        torch_model = torch_model.to(device)
        
        # Convert input to tensor
        if isinstance(x_in, np.ndarray):
            x_tensor = torch.FloatTensor(x_in).to(device)
        else:
            x_tensor = x_in.to(device)
        
        # If no target class specified, use a random different class
        if target_class is None:
            with torch.no_grad():
                torch_model.eval()
                output = torch_model(x_tensor)
                if isinstance(output, (list, tuple)):
                    output = output[0]
                orig_label = torch.argmax(output, dim=1).item()
                num_classes = output.shape[1]
                available_targets = [i for i in range(num_classes) if i != orig_label]
                if len(available_targets) == 0:
                    return None
                target_class = np.random.choice(available_targets)
        
        # Run ET DeepFool
        r_tot, iterations, orig_label_ret, final_label, x_adv, confidence = deepfool_et_tabular(
            data=x_tensor,
            net=torch_model,
            target_class=target_class,
            overshoot=0.02,
            min_confidence=min_confidence,
            max_iter=max_iter,
            device=device,
            debug=False
        )
        
        return x_adv
        
    except Exception as e:
        print(f"ET DeepFool attack failed: {e}")
        return None

###############################################################################
# ADVERSARIAL ATTACK METHODS
###############################################################################
def create_adversarial_attack(classifier, attack_method='PGD', eps=0.3, max_iter=20, 
                             targeted=False, norm=np.inf, num_random_init=0, **kwargs):
    """Create an adversarial attack instance based on the specified method."""
    attack_method = attack_method.upper()
    
    if attack_method == 'PGD':
        return ProjectedGradientDescent(
            estimator=classifier,
            norm=norm,
            eps=eps,
            max_iter=max_iter,
            targeted=targeted,
            num_random_init=num_random_init,
            **kwargs
        )
    elif attack_method == 'FGSM':
        return FastGradientMethod(
            estimator=classifier,
            norm=norm,
            eps=eps,
            targeted=targeted,
            **kwargs
        )

    elif attack_method == 'ETDEEPFOOL':
        # Custom ET DeepFool - handled in generate_dual_adversary
        return None
    elif attack_method == 'HOPSKIPJUMP':
        return HopSkipJump(
            classifier=classifier,
            targeted=targeted,
            max_iter=max_iter,
            max_eval=1000,
            init_eval=100,
            **kwargs
        )
    else:
        raise ValueError(f"Unsupported attack method: {attack_method}")

def generate_dual_adversary(classifier, x_in, orig_label, attack_method='PGD', eps=0.6):
    """Generate dual adversarial examples that bracket the decision boundary."""
    attack_method = attack_method.upper()
    
    # First adversarial attack: untargeted to flip away from original class
    if attack_method in ['FGSM', 'PGD']:
        # For FGSM, implement retry mechanism with increasing epsilon
        if attack_method == 'FGSM':
            current_eps = 0.6  # Start with 0.6
            max_eps = 2.5
            eps_increment = 0.15
            
            while current_eps <= max_eps:
                attack1 = FastGradientMethod(
                    estimator=classifier,
                    norm=np.inf,
                    eps=current_eps,
                    targeted=False
                )
                
                x_adv1 = attack1.generate(x=x_in)
                adv_label1 = np.argmax(classifier.predict(x_adv1), axis=1)[0]
                
                if adv_label1 != orig_label:
                    break
                    
                current_eps += eps_increment
                
            if adv_label1 == orig_label:
                return (False, None)
                
            eps2 = current_eps + 0.2
            attack2 = FastGradientMethod(
                estimator=classifier,
                norm=np.inf,
                eps=eps2,
                targeted=True
            )
            
        else:  # PGD
            attack1 = ProjectedGradientDescent(
                estimator=classifier,
                norm=np.inf,
                eps=eps,
                max_iter=20,
                targeted=False
            )
            
            x_adv1 = attack1.generate(x=x_in)
            adv_label1 = np.argmax(classifier.predict(x_adv1), axis=1)[0]
            
            if adv_label1 == orig_label:
                return (False, None)
                
            eps2 = eps * 1.2 
            attack2 = ProjectedGradientDescent(
                estimator=classifier,
                norm=np.inf,
                eps=eps2,
                max_iter=20,
                targeted=True
            )
        
        target_labels = np.array([orig_label])
        x_adv2 = attack2.generate(x=x_adv1, y=target_labels)

    elif attack_method == 'ETDEEPFOOL':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        pred = classifier.predict(x_in)
        num_classes = pred.shape[1]
        available_targets = [i for i in range(num_classes) if i != orig_label]
        
        if len(available_targets) == 0:
            return (False, None)
        
        target1 = np.random.choice(available_targets)
        x_adv1 = et_deepfool_attack(
            classifier=classifier,
            x_in=x_in,
            target_class=target1,
            max_iter=50,
            device=device,
            min_confidence=60
        )
        
        if x_adv1 is None:
            return (False, None)
        
        adv_label1 = np.argmax(classifier.predict(x_adv1), axis=1)[0]
        if adv_label1 == orig_label:
            return (False, None)
        
        x_adv2 = et_deepfool_attack(
            classifier=classifier,
            x_in=x_adv1,
            target_class=orig_label,
            max_iter=50,
            device=device,
            min_confidence=60
        )
        
        if x_adv2 is None:
            return (False, None)
            
    elif attack_method == 'HOPSKIPJUMP':
        attack1 = HopSkipJump(
            classifier=classifier,
            targeted=False,
            max_iter=20,
            max_eval=1000,
            init_eval=100
        )
        x_adv1 = attack1.generate(x=x_in)
        adv_label1 = np.argmax(classifier.predict(x_adv1), axis=1)[0]
        
        if adv_label1 == orig_label:
            return (False, None)

        attack2 = HopSkipJump(
            classifier=classifier,
            targeted=True,
            max_iter=20,
            max_eval=1000,
            init_eval=100
        )
        target_labels = np.array([orig_label])
        x_adv2 = attack2.generate(x=x_adv1, y=target_labels)
        
    else:
        raise ValueError(f"Unsupported attack method: {attack_method}")
    
    adv_label2 = np.argmax(classifier.predict(x_adv2), axis=1)[0]
    if adv_label2 == orig_label:
        return (True, [x_adv1[0], x_adv2[0]])
    return (False, None)

def generate_neighborhood(x0, radius=0.5, n_samples=50, clip_min=None, clip_max=None, random_state=42):
    """Generate neighborhood points around x0 by adding Gaussian noise."""
    rng = np.random.RandomState(random_state)
    n_feats = x0.shape[1]
    X_perturbed = np.repeat(x0, n_samples, axis=0)
    noise = rng.normal(0, radius, (n_samples, n_feats))
    X_perturbed += noise
    if clip_min is not None and clip_max is not None:
        X_perturbed = np.clip(X_perturbed, clip_min, clip_max)
    return X_perturbed.astype(np.float32)

def get_topk_features_from_lr(lr_model, k=5):
    """Get top-k features from logistic regression coefficients."""
    coefs = lr_model.coef_
    if coefs.ndim == 1:
        # Binary classification case
        coef_abs = np.abs(coefs)
    else:
        # Multi-class case: take the maximum absolute coefficient across all classes
        coef_abs = np.max(np.abs(coefs), axis=0)
    
    top_inds = np.argsort(coef_abs)[::-1][:k]
    return set(top_inds)


###############################################################################
# PROBABILITY-BASED MLP SURROGATE
###############################################################################
class MLPProbabilitySurrogate(BaseEstimator, ClassifierMixin):
    """
    1-layer MLP trained on probability outputs for high-fidelity surrogate modeling.
    
    This model is trained on soft probability targets from the black-box model
    rather than hard class labels, enabling better probability distribution fidelity.
    """
    
    def __init__(self, hidden_dim=128, learning_rate=0.001, epochs=200, batch_size=64, 
                 device='auto', random_state=42):
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device
        self.random_state = random_state
        self.model = None
        self.scaler = None
        self.n_classes_ = None
        self.n_features_ = None
        
    def _setup_device(self):
        """Setup compute device."""
        if self.device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(self.device)
        
    def _create_model(self, n_features, n_classes):
        """Create 1-layer MLP for probability regression."""
        class ProbabilityMLP(nn.Module):
            def __init__(self, n_features, n_classes, hidden_dim):
                super().__init__()
                self.fc1 = nn.Linear(n_features, hidden_dim)
                self.dropout = nn.Dropout(0.1)
                self.fc2 = nn.Linear(hidden_dim, n_classes)
                
            def forward(self, x):
                x = torch.relu(self.fc1(x))
                x = self.dropout(x)
                x = self.fc2(x)
                return torch.softmax(x, dim=1)  # Always output probabilities
                
        return ProbabilityMLP(n_features, n_classes, self.hidden_dim)
        
    def fit(self, X, y_probs):
        """
        Fit the MLP surrogate on probability targets.
        
        Args:
            X: Features 
            y_probs: Probability targets from black-box model (not class labels!)
        """
        # Set random seed
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        
        # Setup
        device = self._setup_device()
        X = np.array(X, dtype=np.float32)
        y_probs = np.array(y_probs, dtype=np.float32)
        
        self.n_features_ = X.shape[1]
        self.n_classes_ = y_probs.shape[1]
        
        # Feature scaling
        self.scaler = SKStandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Convert to tensors
        X_tensor = torch.FloatTensor(X_scaled).to(device)
        y_tensor = torch.FloatTensor(y_probs).to(device)
        
        # Create model
        self.model = self._create_model(self.n_features_, self.n_classes_).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        
        # Use KL divergence for better probability matching
        def kl_div_loss(pred_probs, target_probs):
            # Add small epsilon to avoid log(0)
            epsilon = 1e-8
            pred_probs = torch.clamp(pred_probs, epsilon, 1.0)
            target_probs = torch.clamp(target_probs, epsilon, 1.0)
            return nn.functional.kl_div(torch.log(pred_probs), target_probs, reduction='batchmean')
        
        # Use MSE as fallback, KL divergence as primary
        criterion_kl = kl_div_loss
        criterion_mse = nn.MSELoss()
        
        # Training loop
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        self.model.train()
        for epoch in range(self.epochs):
            total_loss_kl = 0.0
            total_loss_mse = 0.0
            
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                
                # Forward pass
                pred_probs = self.model(batch_X)
                
                # Use KL divergence as primary loss (better for probability matching)
                loss_kl = criterion_kl(pred_probs, batch_y)
                loss_mse = criterion_mse(pred_probs, batch_y)
                
                # Combined loss: primarily KL divergence with small MSE component
                loss = loss_kl + 0.1 * loss_mse
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                total_loss_kl += loss_kl.item()
                total_loss_mse += loss_mse.item()
            
            if epoch % 50 == 0:
                avg_loss_kl = total_loss_kl / len(dataloader)
                avg_loss_mse = total_loss_mse / len(dataloader)
                print(f"   Epoch {epoch}/{self.epochs}, KL Loss: {avg_loss_kl:.6f}, MSE Loss: {avg_loss_mse:.6f}")
        
        self.model.eval()
        return self
        
    def predict_proba(self, X):
        """Predict probability distributions."""
        if self.model is None:
            raise ValueError("Model not fitted yet!")
            
        device = self._setup_device()
        X = np.array(X, dtype=np.float32)
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(device)
        
        self.model.eval()
        with torch.no_grad():
            probs = self.model(X_tensor)
            return probs.cpu().numpy()
            
    def predict(self, X):
        """Predict class labels (argmax of probabilities)."""
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)
        
    def decision_function(self, X):
        """Decision function for sklearn compatibility."""
        return self.predict_proba(X)


###############################################################################
# ABLE CORE IMPLEMENTATION
###############################################################################
def generate_able_explanation(classifier, x_test, X_train, feature_names, 
                             scaler, ht, attack_method='PGD', num_adversarial_pairs=50,
                             neighbor_radius=0.5, num_neighbors=100, top_k=5):
    """
    Generate ABLE explanation for a test instance.
    
    Args:
        classifier: Trained ART classifier
        x_test: Test instance (1D array)
        X_train: Training data for clip bounds
        feature_names: List of feature names
        scaler: StandardScaler used for feature scaling
        ht: RDT HyperTransformer used for feature transformation
        attack_method: Attack method ('PGD', 'FGSM', 'DEEPFOOL', 'HOPSKIPJUMP')
        num_adversarial_pairs: Number of adversarial pairs to generate
        neighbor_radius: Radius for neighborhood generation
        num_neighbors: Number of neighbors to generate
        top_k: Number of top features to return
        
    Returns:
        dict: Results containing explanation and metrics
    """
    # Ensure x_test is 2D
    if len(x_test.shape) == 1:
        x_test = x_test.reshape(1, -1)
    
    x_test = x_test.astype(np.float32)
    
    # Get original prediction
    orig_pred = classifier.predict(x_test)
    orig_label = np.argmax(orig_pred, axis=1)[0]
    
    # Generate neighborhood
    X_neighbors = generate_neighborhood(
        x_test, radius=neighbor_radius, n_samples=num_neighbors,
        clip_min=X_train.min(), clip_max=X_train.max()
    )
    
    # Generate adversarial pairs
    X_adv_all = []
    count_success = 0
    count_trials = 0
    
    for i in range(num_adversarial_pairs):
        count_trials += 1
        success, X_adv_pair = generate_dual_adversary(
            classifier, x_test, orig_label, attack_method=attack_method
        )
        if success:
            X_adv_all.extend(X_adv_pair)
            count_success += 1
        
        if count_success >= num_adversarial_pairs:
            break
    
    if len(X_adv_all) == 0:
        return None
    
    X_adv_all = np.array(X_adv_all).astype(np.float32)
    
    # Combine neighbors and adversarial examples
    X_combined = np.vstack([X_neighbors, X_adv_all])
    
    # Get predictions for combined data
    y_combined = np.argmax(classifier.predict(X_combined), axis=1)
    
    # Train logistic regression surrogate
    lr_model = LogisticRegression(
        C=1.0, 
        solver='liblinear', 
        random_state=42, 
        max_iter=1000
    )
    lr_model.fit(X_combined, y_combined)
    
    y_pred_lr = lr_model.predict_proba(X_combined)
    y_pred_bb = classifier.predict(X_combined)
    
    # Handle shape mismatch between black-box and surrogate predictions
    if y_pred_bb.shape[1] != y_pred_lr.shape[1]:
        # If surrogate has fewer classes, pad with zeros
        if y_pred_lr.shape[1] < y_pred_bb.shape[1]:
            padding = np.zeros((y_pred_lr.shape[0], y_pred_bb.shape[1] - y_pred_lr.shape[1]))
            y_pred_lr = np.hstack([y_pred_lr, padding])
        # If surrogate has more classes, truncate
        elif y_pred_lr.shape[1] > y_pred_bb.shape[1]:
            y_pred_lr = y_pred_lr[:, :y_pred_bb.shape[1]]
    
    # Get top-k features
    top_features = get_topk_features_from_lr(lr_model, k=top_k)
    top_feature_names = [feature_names[i] for i in sorted(top_features)]
    
    # Get feature importance scores
    coefs = lr_model.coef_
    if coefs.ndim == 1:
        feature_importance = np.abs(coefs)
    else:
        feature_importance = np.max(np.abs(coefs), axis=0)
    
    top_feature_scores = [(feature_names[i], feature_importance[i]) for i in sorted(top_features)]
    top_feature_scores.sort(key=lambda x: x[1], reverse=True)
    
    # Get original values for top-k features (reverse transform to get meaningful values)
    try:
        x_test_unscaled = scaler.inverse_transform(x_test)
        
        import pandas as pd
        x_test_df = pd.DataFrame(x_test_unscaled, columns=feature_names)
        x_test_original = ht.reverse_transform(x_test_df)
        
        top_feature_values = []
        for i in sorted(top_features):
            feature_name = feature_names[i]
            
            original_value = x_test_unscaled[0, i]
            
            if '_' in feature_name and feature_name.split('_')[0] in x_test_original.columns:
                base_feature = feature_name.split('_')[0]
                original_value = x_test_original[base_feature].iloc[0]
            elif feature_name in x_test_original.columns:
                original_value = x_test_original[feature_name].iloc[0]
            
            top_feature_values.append((feature_name, original_value))
            
    except Exception as e:
        print(f"Warning: Could not fully reverse transform values, using unscaled values. Error: {e}")
        x_test_unscaled = scaler.inverse_transform(x_test)
        top_feature_values = []
        for i in sorted(top_features):
            feature_name = feature_names[i]
            original_value = x_test_unscaled[0, i]
            top_feature_values.append((feature_name, original_value))
    
    importance_order = {name: idx for idx, (name, _) in enumerate(top_feature_scores)}
    top_feature_values.sort(key=lambda x: importance_order[x[0]])
    
    return {
        'top_features': top_feature_names,
        'feature_scores': top_feature_scores,
        'feature_values': top_feature_values,
    }

###############################################################################
# GLOBAL SURROGATE MODEL IMPLEMENTATION
###############################################################################
def sample_data_points(X_data, num_samples=50, sampling_method='random', random_state=42):
    """
    Sample data points for global surrogate model construction.
    
    Args:
        X_data: Input data to sample from
        num_samples: Number of points to sample
        sampling_method: Method for sampling ('random', 'stratified', 'diverse')
        random_state: Random seed for reproducibility
        
    Returns:
        np.ndarray: Sampled data points
    """
    rng = np.random.RandomState(random_state)
    n_total = X_data.shape[0]
    
    if sampling_method == 'random':
        # Simple random sampling
        indices = rng.choice(n_total, size=min(num_samples, n_total), replace=False)
        return X_data[indices]
    
    elif sampling_method == 'stratified':
        # For stratified sampling, we'd need labels - fallback to random for now
        print("Warning: Stratified sampling not implemented, using random sampling")
        indices = rng.choice(n_total, size=min(num_samples, n_total), replace=False)
        return X_data[indices]
    
    elif sampling_method == 'diverse':
        # Simple diversity-based sampling using k-means clustering centers
        try:
            from sklearn.cluster import KMeans
            if num_samples >= n_total:
                return X_data
            
            # Use k-means to find diverse points
            kmeans = KMeans(n_clusters=num_samples, random_state=random_state, n_init=10)
            kmeans.fit(X_data)
            
            # Find closest points to cluster centers
            from sklearn.metrics.pairwise import euclidean_distances
            distances = euclidean_distances(kmeans.cluster_centers_, X_data)
            closest_indices = np.argmin(distances, axis=1)
            
            return X_data[closest_indices]
        except ImportError:
            print("Warning: sklearn not available for diverse sampling, using random sampling")
            indices = rng.choice(n_total, size=min(num_samples, n_total), replace=False)
            return X_data[indices]
    
    else:
        raise ValueError(f"Unknown sampling method: {sampling_method}")


def generate_global_surrogate_model(classifier, X_data, X_train, feature_names, 
                                   scaler, ht, attack_method='PGD', 
                                   num_sample_points=100, sampling_method='random',
                                   num_adversarial_pairs_per_point=10,
                                   neighbor_radius=0.5, num_neighbors_per_point=20,
                                   surrogate_model_type='LogisticRegression',
                                   random_state=42):
    """
    Generate ABLE-based global surrogate model using only adversarial examples.
    
    This function implements the adversarial-only global surrogate approach:
    1. Sample data points from the input data
    2. For each sampled point, generate adversarial pairs that bracket decision boundaries  
    3. Train a global surrogate model on pure adversarial examples only
    
    Args:
        classifier: Trained ART classifier (black-box model)
        X_data: Data to sample from (typically training or test data)  
        X_train: Training data for clip bounds (used for adversarial generation)
        feature_names: List of feature names
        scaler: StandardScaler used for feature scaling
        ht: RDT HyperTransformer used for feature transformation
        attack_method: Attack method ('PGD', 'FGSM', 'ETDEEPFOOL', 'HOPSKIPJUMP')
        num_sample_points: Number of data points to sample
        sampling_method: Method for sampling data points ('random', 'diverse')
        num_adversarial_pairs_per_point: Number of adversarial pairs per sampled point
        neighbor_radius: Not used in adversarial-only mode (kept for compatibility)
        num_neighbors_per_point: Not used in adversarial-only mode (kept for compatibility)
        surrogate_model_type: Type of surrogate model ('LogisticRegression', 'RandomForest')
        random_state: Random seed for reproducibility
        
    Returns:
        tuple: (surrogate_model, train_fidelity, num_adversarial_examples, 
                num_neighborhood_points, successful_points, total_sample_points, 
                X_combined, y_combined, feature_names)
    """
    print(f"🚀 Starting Global ABLE Surrogate Model Generation (Adversarial-Only)")
    print(f"   • Sampling Method: {sampling_method}")
    print(f"   • Sample Points: {num_sample_points}")
    print(f"   • Attack Method: {attack_method}")
    print(f"   • Adversarial Pairs per Point: {num_adversarial_pairs_per_point}")
    print(f"   • Surrogate Model: {surrogate_model_type}")
    print(f"   • Training Strategy: Pure adversarial examples only")
    
    # Sample data points
    sampled_points = sample_data_points(
        X_data, 
        num_samples=num_sample_points, 
        sampling_method=sampling_method,
        random_state=random_state
    )
    print(f"📊 Sampled {len(sampled_points)} data points")
    
    # Initialize storage for all generated data
    all_X_data = []
    all_y_labels = []
    all_y_probs = []  # Store probability targets for high-fidelity training
    
    successful_points = 0
    total_adversarial_examples = 0
    total_neighborhood_points = 0
    
    # Process each sampled point
    for i, x_sample in enumerate(sampled_points):
        if len(x_sample.shape) == 1:
            x_sample = x_sample.reshape(1, -1)
        
        # Get original prediction
        orig_pred = classifier.predict(x_sample.astype(np.float32))
        orig_label = np.argmax(orig_pred, axis=1)[0]
        
        # Generate adversarial pairs for this sample point (ONLY adversarial examples)
        X_adv_for_point = []
        adv_success_count = 0
        
        for j in range(num_adversarial_pairs_per_point):
            success, X_adv_pair = generate_dual_adversary(
                classifier, x_sample, orig_label, attack_method=attack_method
            )
            if success:
                X_adv_for_point.extend(X_adv_pair)
                adv_success_count += 1
        
        if len(X_adv_for_point) > 0:
            X_adv_array = np.array(X_adv_for_point).astype(np.float32)
            
            # Get probability targets instead of class labels for high-fidelity training
            y_adv_raw = classifier.predict(X_adv_array)  # Get output from classifier
            
            # Ensure we have proper probabilities (convert logits if needed)
            if np.any(y_adv_raw < 0) or np.any(np.sum(y_adv_raw, axis=1) < 0.8):
                # Likely logits - apply softmax to convert to probabilities
                y_adv_probs = np.exp(y_adv_raw) / np.sum(np.exp(y_adv_raw), axis=1, keepdims=True)
            else:
                # Already probabilities
                y_adv_probs = y_adv_raw
            
            y_adv_classes = np.argmax(y_adv_probs, axis=1)  # Class labels from probabilities
            
            # Add adversarial data
            all_X_data.append(X_adv_array)
            all_y_labels.extend(y_adv_classes)  # Class labels for LR compatibility
            all_y_probs.append(y_adv_probs)     # Proper probability targets for MLP training
            total_adversarial_examples += len(X_adv_array)
            successful_points += 1
        
        # Progress update
        if (i + 1) % max(1, num_sample_points // 10) == 0:
            progress = (i + 1) / len(sampled_points) * 100
            print(f"⚡ Progress: {progress:.1f}% ({i+1}/{len(sampled_points)} points processed)")
    
    if len(all_X_data) == 0:
        print("❌ Error: No data generated for global surrogate model")
        return None
    
    # Combine all data
    X_combined = np.vstack(all_X_data)
    y_combined = np.array(all_y_labels)
    
    # Combine probability targets if available
    if len(all_y_probs) > 0:
        y_probs_combined = np.vstack(all_y_probs)
    else:
        y_probs_combined = None
    
    print(f"📈 Data Generation Summary:")
    print(f"   • Successful sample points: {successful_points}/{len(sampled_points)}")
    print(f"   • Total adversarial examples: {total_adversarial_examples}")
    print(f"   • Training data (adversarial only): {len(X_combined)} samples")
    
    # Check if we have proper probability targets
    if len(all_y_probs) > 0:
        sample_probs = all_y_probs[0][:5] if len(all_y_probs[0]) >= 5 else all_y_probs[0]
        prob_sums = np.sum(sample_probs, axis=1)
        print(f"   • Sample probability targets: {sample_probs[:2].tolist()}")
        print(f"   • Probability sums (should be ~1.0): {prob_sums[:5].tolist()}")
    
    # Train global surrogate model
    print(f"🎯 Training {surrogate_model_type} surrogate model...")
    
    if surrogate_model_type == 'LogisticRegression':
        # Traditional approach: train on class labels
        print(f"   • Training strategy: Class label targets")
        surrogate_model = LogisticRegression(
            C=1.0, 
            solver='liblinear', 
            random_state=random_state, 
            max_iter=2000
        )
        surrogate_model.fit(X_combined, y_combined)
        
    elif surrogate_model_type == 'MLPProbability':
        # High-fidelity approach: train on probability targets
        print(f"   • Training strategy: Probability distribution targets (KL divergence + MSE loss)")
        surrogate_model = MLPProbabilitySurrogate(
            hidden_dim=128,
            learning_rate=0.001,
            epochs=200,
            batch_size=min(64, len(X_combined) // 4),
            device='auto',
            random_state=random_state
        )
        if y_probs_combined is not None:
            surrogate_model.fit(X_combined, y_probs_combined)
        else:
            raise ValueError("No probability targets available for MLP training")
            
    elif surrogate_model_type == 'RandomForest':
        # Tree-based approach: train on class labels
        print(f"   • Training strategy: Class label targets")
        from sklearn.ensemble import RandomForestClassifier
        surrogate_model = RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1
        )
        surrogate_model.fit(X_combined, y_combined)
        
    else:
        raise ValueError(f"Unsupported surrogate model type: {surrogate_model_type}")
    
    print(f"   • Surrogate model training completed!")
    
    # Evaluate surrogate model fidelity on training data
    y_pred_surrogate_train = surrogate_model.predict(X_combined)
    y_pred_blackbox_train = np.argmax(classifier.predict(X_combined), axis=1)
    
    from sklearn.metrics import accuracy_score, classification_report
    train_fidelity = accuracy_score(y_pred_blackbox_train, y_pred_surrogate_train)
    
    print(f"✅ Global surrogate model trained!")
    print(f"   • Training fidelity: {train_fidelity:.4f}")
    
    return surrogate_model, train_fidelity, total_adversarial_examples, total_neighborhood_points, successful_points, len(sampled_points), X_combined, y_combined, feature_names


def evaluate_global_surrogate_on_test_set(surrogate_model, classifier, X_test, y_test, feature_names, detailed_report=False, probability_fidelity=True):
    """
    Evaluate the global surrogate model on the held-out test set.
    
    Args:
        surrogate_model: Trained global surrogate model
        classifier: Black-box classifier
        X_test: Test features
        y_test: True test labels
        feature_names: List of feature names
        detailed_report: Whether to show detailed classification reports
        probability_fidelity: Whether to calculate probability-based fidelity metrics
        
    Returns:
        dict: Test evaluation results
    """
    print(f"📊 Evaluating global surrogate model on held-out test set...")
    
    # Get class predictions from both models
    y_pred_surrogate = surrogate_model.predict(X_test)
    
    # Get proper probabilities from ART classifier (ensure they're probabilities, not logits)
    y_prob_blackbox_raw = classifier.predict(X_test)
    
    # Check if we got logits or probabilities and convert appropriately
    if np.any(y_prob_blackbox_raw < 0) or np.any(np.sum(y_prob_blackbox_raw, axis=1) < 0.8):
        # Likely logits - apply softmax to convert to probabilities
        print(f"   • Converting black-box logits to probabilities...")
        y_prob_blackbox = np.exp(y_prob_blackbox_raw) / np.sum(np.exp(y_prob_blackbox_raw), axis=1, keepdims=True)
    else:
        # Already probabilities
        y_prob_blackbox = y_prob_blackbox_raw
    
    y_pred_blackbox = np.argmax(y_prob_blackbox, axis=1)
    
    # Calculate basic metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, mean_squared_error
    
    # Surrogate accuracy against true labels
    surrogate_accuracy = accuracy_score(y_test, y_pred_surrogate)
    
    # Black-box accuracy against true labels  
    blackbox_accuracy = accuracy_score(y_test, y_pred_blackbox)
    
    # CLASS-BASED FIDELITY: agreement between surrogate and black-box class predictions
    class_fidelity = accuracy_score(y_pred_blackbox, y_pred_surrogate)
    
    # PROBABILITY-BASED FIDELITY METRICS (optional for performance)
    if probability_fidelity:
        # Get probability distributions from surrogate model
        y_prob_surrogate = surrogate_model.predict_proba(X_test)
    
        # 1. Jensen-Shannon divergence based fidelity (measures distribution similarity)
        try:
            from scipy.spatial.distance import jensenshannon
            js_distances = []
            valid_samples = 0
            
            for p_bb, p_sur in zip(y_prob_blackbox, y_prob_surrogate):
                # Ensure probability distributions are valid (sum to 1, no negatives)
                p_bb = np.maximum(p_bb, 1e-10)
                p_sur = np.maximum(p_sur, 1e-10)
                
                # Normalize to ensure they sum to 1
                p_bb = p_bb / np.sum(p_bb)
                p_sur = p_sur / np.sum(p_sur)
                
                # Check for valid distributions
                if (np.sum(p_bb) > 0.99 and np.sum(p_bb) < 1.01 and 
                    np.sum(p_sur) > 0.99 and np.sum(p_sur) < 1.01 and
                    not np.any(np.isnan(p_bb)) and not np.any(np.isnan(p_sur))):
                    js_dist = jensenshannon(p_bb, p_sur)
                    if not np.isnan(js_dist) and not np.isinf(js_dist):
                        js_distances.append(js_dist)
                        valid_samples += 1
            
            if len(js_distances) > 0:
                prob_fidelity_js = 1 - np.mean(js_distances)
                print(f"   • JS calculation: {valid_samples}/{len(y_prob_blackbox)} valid samples")
            else:
                prob_fidelity_js = None
                print(f"   • JS calculation failed: no valid probability pairs")
                
        except ImportError:
            prob_fidelity_js = None
        
        # 2. Mean Squared Error between probability distributions
        try:
            # Handle different shapes if needed
            if y_prob_blackbox.shape != y_prob_surrogate.shape:
                min_classes = min(y_prob_blackbox.shape[1], y_prob_surrogate.shape[1])
                y_prob_bb_aligned = y_prob_blackbox[:, :min_classes]
                y_prob_sur_aligned = y_prob_surrogate[:, :min_classes]
            else:
                y_prob_bb_aligned = y_prob_blackbox
                y_prob_sur_aligned = y_prob_surrogate
            
            # Filter out invalid values
            valid_mask = (~np.isnan(y_prob_bb_aligned).any(axis=1) & 
                         ~np.isnan(y_prob_sur_aligned).any(axis=1) &
                         ~np.isinf(y_prob_bb_aligned).any(axis=1) &
                         ~np.isinf(y_prob_sur_aligned).any(axis=1))
            
            if np.sum(valid_mask) > 0:
                y_prob_bb_valid = y_prob_bb_aligned[valid_mask]
                y_prob_sur_valid = y_prob_sur_aligned[valid_mask]
                
                mse_prob = mean_squared_error(y_prob_bb_valid.flatten(), y_prob_sur_valid.flatten())
                
                # For binary classification: max MSE = 2.0 (when [1,0] vs [0,1])
                # For multi-class: max MSE = 2.0 (still bounded)
                max_possible_mse = 2.0
                prob_fidelity_mse = 1 - (mse_prob / max_possible_mse)  # Normalize to [0,1]
                
                # Clip to [0,1] range in case MSE exceeds theoretical max
                prob_fidelity_mse = np.clip(prob_fidelity_mse, 0.0, 1.0)
                
                print(f"   • MSE raw: {mse_prob:.4f}, normalized: {prob_fidelity_mse:.4f}")
                print(f"   • Valid samples for MSE: {np.sum(valid_mask)}/{len(y_prob_blackbox)}")
            else:
                prob_fidelity_mse = None
                print(f"   • MSE calculation failed: no valid samples")
        except Exception as e:
            prob_fidelity_mse = None
            print(f"   • MSE calculation error: {e}")
        
        # 3. Confidence-weighted class fidelity (weight agreement by black-box confidence)
        try:
            confidences = np.max(y_prob_blackbox, axis=1)
            class_agreement = (y_pred_blackbox == y_pred_surrogate).astype(float)
            confidence_weighted_fidelity = np.average(class_agreement, weights=confidences)
        except:
            confidence_weighted_fidelity = None
        
        # 4. Top-class probability correlation (how well surrogate matches black-box confidence)
        try:
            bb_max_probs = np.max(y_prob_blackbox, axis=1)
            sur_max_probs = np.max(y_prob_surrogate, axis=1)
            prob_correlation = np.corrcoef(bb_max_probs, sur_max_probs)[0, 1]
        except:
            prob_correlation = None
    else:
        # Skip probability-based calculations
        y_prob_surrogate = None
        y_prob_blackbox = None
        prob_fidelity_js = None
        prob_fidelity_mse = None
        confidence_weighted_fidelity = None
        prob_correlation = None
    
    # Additional metrics for surrogate vs true labels
    try:
        surrogate_precision = precision_score(y_test, y_pred_surrogate, average='weighted', zero_division=0)
        surrogate_recall = recall_score(y_test, y_pred_surrogate, average='weighted', zero_division=0)
        surrogate_f1 = f1_score(y_test, y_pred_surrogate, average='weighted', zero_division=0)
    except:
        surrogate_precision = surrogate_recall = surrogate_f1 = 0.0
    
    print(f"   • Test set size: {len(X_test)} samples")
    print(f"   • Surrogate accuracy vs true labels: {surrogate_accuracy:.4f}")
    print(f"   • Black-box accuracy vs true labels: {blackbox_accuracy:.4f}")
    print(f"   • Surrogate precision: {surrogate_precision:.4f}")
    print(f"   • Surrogate recall: {surrogate_recall:.4f}")
    print(f"   • Surrogate F1-score: {surrogate_f1:.4f}")
    
    # Add diagnostic information for probability-based surrogates
    if probability_fidelity:
        print(f"\n   🔍 Probability Distribution Diagnostics:")
        
        # Sample a few predictions to check
        sample_idx = np.random.choice(len(X_test), min(5, len(X_test)), replace=False)
        print(f"   Sample predictions (first 5):")
        
        for i, idx in enumerate(sample_idx):
            bb_probs = y_prob_blackbox[idx]
            sur_probs = y_prob_surrogate[idx]
            bb_pred = y_pred_blackbox[idx] 
            sur_pred = y_pred_surrogate[idx]
            
            print(f"     Sample {i+1}: BB=[{bb_probs[0]:.3f}, {bb_probs[1]:.3f}] (pred={bb_pred}), "
                  f"SUR=[{sur_probs[0]:.3f}, {sur_probs[1]:.3f}] (pred={sur_pred})")
        
        # Overall statistics
        bb_conf_mean = np.mean(np.max(y_prob_blackbox, axis=1))
        sur_conf_mean = np.mean(np.max(y_prob_surrogate, axis=1))
        print(f"   • Black-box mean confidence: {bb_conf_mean:.4f}")
        print(f"   • Surrogate mean confidence: {sur_conf_mean:.4f}")
        
        # Probability sum check (should be close to 1.0)
        bb_sum_mean = np.mean(np.sum(y_prob_blackbox, axis=1))
        sur_sum_mean = np.mean(np.sum(y_prob_surrogate, axis=1))  
        print(f"   • Black-box probability sum: {bb_sum_mean:.4f} (should be ~1.0)")
        print(f"   • Surrogate probability sum: {sur_sum_mean:.4f} (should be ~1.0)")
        
        # Check for invalid probabilities
        sur_invalid = np.sum(np.isnan(y_prob_surrogate)) + np.sum(np.isinf(y_prob_surrogate))
        bb_invalid = np.sum(np.isnan(y_prob_blackbox)) + np.sum(np.isinf(y_prob_blackbox))
        print(f"   • Invalid surrogate probabilities: {sur_invalid}")
        print(f"   • Invalid black-box probabilities: {bb_invalid}")
        
        # Check for proper probability ranges
        bb_out_of_range = np.sum((y_prob_blackbox < 0) | (y_prob_blackbox > 1))
        sur_out_of_range = np.sum((y_prob_surrogate < 0) | (y_prob_surrogate > 1))
        print(f"   • Black-box values out of [0,1]: {bb_out_of_range}")
        print(f"   • Surrogate values out of [0,1]: {sur_out_of_range}")
    
    print(f"\n   📊 Fidelity Metrics (Surrogate vs Black-box):")
    print(f"   • Class-based Fidelity: {class_fidelity:.4f}")
    if prob_fidelity_js is not None:
        print(f"   • Probability Fidelity (JS): {prob_fidelity_js:.4f}")
    if prob_fidelity_mse is not None:
        print(f"   • Probability Fidelity (MSE): {prob_fidelity_mse:.4f}")
    if confidence_weighted_fidelity is not None:
        print(f"   • Confidence-weighted Fidelity: {confidence_weighted_fidelity:.4f}")
    if prob_correlation is not None:
        print(f"   • Probability Correlation: {prob_correlation:.4f}")
    
    # Show detailed classification reports if requested
    if detailed_report:
        print(f"\n📋 Detailed Classification Reports:")
        print(f"─" * 70)
        
        print(f"\n🎯 Surrogate Model vs True Labels:")
        try:
            surrogate_report = classification_report(y_test, y_pred_surrogate, zero_division=0)
            print(surrogate_report)
        except:
            print("   Could not generate classification report for surrogate model")
            
        print(f"\n🤖 Black-box Model vs True Labels:")
        try:
            blackbox_report = classification_report(y_test, y_pred_blackbox, zero_division=0)
            print(blackbox_report)
        except:
            print("   Could not generate classification report for black-box model")
            
        print(f"\n🔄 Surrogate vs Black-box Agreement:")
        try:
            fidelity_report = classification_report(y_pred_blackbox, y_pred_surrogate, zero_division=0)
            print(fidelity_report)
        except:
            print("   Could not generate fidelity classification report")
    
    # Feature importance from the surrogate model
    if hasattr(surrogate_model, 'coef_'):
        # Logistic Regression
        coefs = surrogate_model.coef_
        if coefs.ndim == 1:
            feature_importance = np.abs(coefs)
        else:
            feature_importance = np.max(np.abs(coefs), axis=0)
    elif hasattr(surrogate_model, 'feature_importances_'):
        # Random Forest
        feature_importance = surrogate_model.feature_importances_
    elif isinstance(surrogate_model, MLPProbabilitySurrogate):
        # MLP Probability Surrogate: use gradient-based feature importance
        try:
            # Simple gradient-based importance: average gradient magnitude
            device = surrogate_model._setup_device()
            X_sample = torch.FloatTensor(X_test[:100]).to(device)  # Use sample for efficiency
            if hasattr(surrogate_model, 'scaler') and surrogate_model.scaler is not None:
                X_sample = torch.FloatTensor(surrogate_model.scaler.transform(X_test[:100])).to(device)
            
            X_sample.requires_grad_(True)
            surrogate_model.model.eval()
            
            # Forward pass
            outputs = surrogate_model.model(X_sample)
            
            # Compute gradients for each class and take mean
            gradients = []
            for class_idx in range(outputs.shape[1]):
                grad_outputs = torch.zeros_like(outputs)
                grad_outputs[:, class_idx] = 1.0
                grad = torch.autograd.grad(outputs, X_sample, grad_outputs=grad_outputs, 
                                         retain_graph=True, create_graph=False)[0]
                gradients.append(grad.abs().mean(dim=0).cpu().numpy())
            
            # Average importance across classes
            feature_importance = np.mean(gradients, axis=0)
        except:
            # Fallback to uniform importance
            feature_importance = np.ones(len(feature_names))
    else:
        feature_importance = np.ones(len(feature_names))
    
    # Get top features globally
    top_feature_indices = np.argsort(feature_importance)[::-1]
    global_feature_ranking = [
        (feature_names[i], feature_importance[i]) 
        for i in top_feature_indices
    ]
    
    return {
        'test_size': len(X_test),
        'surrogate_accuracy': surrogate_accuracy,
        'blackbox_accuracy': blackbox_accuracy,
        # Class-based fidelity (backward compatibility)
        'test_fidelity': class_fidelity,  # Keep for backward compatibility
        'class_fidelity': class_fidelity,
        # Probability-based fidelity metrics
        'prob_fidelity_js': prob_fidelity_js,
        'prob_fidelity_mse': prob_fidelity_mse, 
        'confidence_weighted_fidelity': confidence_weighted_fidelity,
        'prob_correlation': prob_correlation,
        # Other metrics
        'surrogate_precision': surrogate_precision,
        'surrogate_recall': surrogate_recall,
        'surrogate_f1': surrogate_f1,
        'global_feature_ranking': global_feature_ranking,
        'y_pred_surrogate': y_pred_surrogate,
        'y_pred_blackbox': y_pred_blackbox,
        'y_prob_surrogate': y_prob_surrogate,
        'y_prob_blackbox': y_prob_blackbox
    }


###############################################################################
# COMMAND LINE INTERFACE
###############################################################################
def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="ABLE Global Surrogate Model Generator (Adversarial-Only + High-Fidelity Probability Training)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic global surrogate models (adversarial-only):
  python able.py --model MLP --dataset adult --sample-points 100 --attack PGD
  python able.py --model TabNet --dataset car --sample-points 50 --sampling diverse --surrogate-model RandomForest
  python able.py --model MLP --dataset adult --attack ETDEEPFOOL --adversarial-pairs-per-point 5
  
  # High-fidelity probability surrogate (recommended):
  python able.py --model MLP --dataset adult --surrogate-model MLPProbability --sample-points 100
  python able.py --model TabNet --dataset car --surrogate-model MLPProbability --sampling diverse
  
  # Advanced configurations:
  python able.py --model TabTransformer --dataset covertype --sample-points 200 --attack FGSM --adversarial-pairs-per-point 15
  python able.py --model TabNet --dataset mushroom --sampling diverse --surrogate-model MLPProbability --save-model global_surrogate.pkl
        """
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        choices=['MLP', 'TabNet', 'TabTransformer'],
        help='Black-box model to use'
    )
    
    parser.add_argument(
        '--dataset',
        type=str,
        required=True,
        choices=['credit', 'adult', 'breast_cancer', 'mushroom', 'car', 'covertype'],
        help='Dataset to use'
    )
    
    parser.add_argument(
        '--attack',
        type=str,
        default='PGD',
        choices=['PGD', 'FGSM', 'ETDEEPFOOL', 'HOPSKIPJUMP'],
        help='Adversarial attack method (default: PGD)'
    )
    
    parser.add_argument(
        '--radius',
        type=float,
        default=0.5,
        help='Neighborhood radius for sampling around each point (default: 0.5)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cuda', 'cpu'],
        help='Device to use (default: auto)'
    )
    
    parser.add_argument(
        '--sample-points',
        type=int,
        default=100,
        help='Number of data points to sample for global surrogate (default: 100)'
    )
    
    parser.add_argument(
        '--sampling',
        type=str,
        default='random',
        choices=['random', 'diverse'],
        help='Sampling method for data points (default: random)'
    )
    
    parser.add_argument(
        '--adversarial-pairs-per-point',
        type=int,
        default=10,
        help='Number of adversarial pairs per sampled point (default: 10)'
    )
    
    parser.add_argument(
        '--neighbors-per-point',
        type=int,
        default=20,
        help='Number of neighbors per sampled point (default: 20)'
    )
    
    parser.add_argument(
        '--surrogate-model',
        type=str,
        default='LogisticRegression',
        choices=['LogisticRegression', 'RandomForest', 'MLPProbability'],
        help='Type of surrogate model (default: LogisticRegression, MLPProbability for high probability fidelity)'
    )
    
    parser.add_argument(
        '--save-model',
        type=str,
        default=None,
        help='Path to save the global surrogate model (optional)'
    )
    
    parser.add_argument(
        '--detailed-report',
        action='store_true',
        help='Show detailed classification report for test set evaluation'
    )
    
    parser.add_argument(
        '--probability-fidelity',
        action='store_true',
        default=True,
        help='Calculate probability-based fidelity metrics (default: True)'
    )
    
    parser.add_argument(
        '--no-probability-fidelity',
        action='store_false',
        dest='probability_fidelity',
        help='Skip probability-based fidelity calculations (faster for large test sets)'
    )
    
    return parser.parse_args()

def main():
    """Main function to generate ABLE global surrogate models."""
    args = parse_arguments()
    
    # Set device
    if args.device == 'auto':
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print(f"🔧 Using device: {device}")
    
    # Load dataset
    X_train, X_test, y_train, y_test, feature_names, scaler, ht, num_classes = load_dataset(args.dataset)
    input_dim = X_train.shape[1]
    
    print(f"📊 Dataset: {args.dataset}")
    print(f"   • Training samples: {len(X_train)}")
    print(f"   • Test samples: {len(X_test)}")
    print(f"   • Features: {len(feature_names)}")
    print(f"   • Classes: {num_classes}")
    
    # Create and train model
    print(f"🤖 Training {args.model} model...")
    classifier = create_and_train_model(
        args.model, X_train, y_train, X_test, y_test, 
        input_dim, num_classes, device
    )
    
    # Generate global surrogate model
    print(f"\n🌐 GENERATING GLOBAL SURROGATE MODEL")
    
    # Use training data for sampling (could also use test data)
    X_data_for_sampling = X_train
    
    training_result = generate_global_surrogate_model(
        classifier=classifier,
        X_data=X_data_for_sampling,
        X_train=X_train,
        feature_names=feature_names,
        scaler=scaler,
        ht=ht,
        attack_method=args.attack,
        num_sample_points=args.sample_points,
        sampling_method=args.sampling,
        num_adversarial_pairs_per_point=args.adversarial_pairs_per_point,
        neighbor_radius=args.radius,
        num_neighbors_per_point=args.neighbors_per_point,
        surrogate_model_type=args.surrogate_model,
        random_state=42
    )
    
    if training_result:
        # Unpack training results
        (surrogate_model, train_fidelity, num_adversarial_examples, 
         num_neighborhood_points, successful_points, total_sample_points, 
         X_combined, y_combined, feature_names_used) = training_result
        
        # Evaluate on held-out test set
        test_result = evaluate_global_surrogate_on_test_set(
            surrogate_model=surrogate_model,
            classifier=classifier, 
            X_test=X_test,
            y_test=y_test,
            feature_names=feature_names,
            detailed_report=args.detailed_report,
            probability_fidelity=args.probability_fidelity
        )
        
        # Display comprehensive results
        print(f"\n🎯 GLOBAL SURROGATE MODEL RESULTS")
        print(f"═" * 70)
        print(f"Dataset: {args.dataset}")
        print(f"Black-box Model: {args.model}")
        print(f"Attack Method: ABLE_{args.attack}")
        print(f"Surrogate Model: {args.surrogate_model}")
        print(f"\n📈 Training Metrics:")
        print(f"   • Training Data Size: {len(X_combined)} (adversarial examples only)")
        print(f"   • Adversarial Examples: {num_adversarial_examples}")
        print(f"   • Successful Sample Points: {successful_points}/{total_sample_points}")
        print(f"   • Training Fidelity: {train_fidelity:.4f}")
        print(f"   • Training Strategy: Pure adversarial boundary focus")
        
        print(f"\n🧪 Test Set Performance:")
        print(f"   • Test Set Size: {test_result['test_size']}")
        print(f"   • Black-box Accuracy: {test_result['blackbox_accuracy']:.4f}")
        print(f"   • Surrogate Accuracy: {test_result['surrogate_accuracy']:.4f}")
        print(f"   • Surrogate Precision: {test_result['surrogate_precision']:.4f}")
        print(f"   • Surrogate Recall: {test_result['surrogate_recall']:.4f}")
        print(f"   • Surrogate F1-Score: {test_result['surrogate_f1']:.4f}")
        
        print(f"\n📊 Fidelity Analysis (Surrogate ↔ Black-box):")
        print(f"   • Class-based Fidelity: {test_result['class_fidelity']:.4f}")
        if test_result['prob_fidelity_js'] is not None:
            print(f"   • Probability Fidelity (JS): {test_result['prob_fidelity_js']:.4f}")
        if test_result['prob_fidelity_mse'] is not None:
            print(f"   • Probability Fidelity (MSE): {test_result['prob_fidelity_mse']:.4f}")
        if test_result['confidence_weighted_fidelity'] is not None:
            print(f"   • Confidence-weighted Fidelity: {test_result['confidence_weighted_fidelity']:.4f}")
        if test_result['prob_correlation'] is not None:
            print(f"   • Probability Correlation: {test_result['prob_correlation']:.4f}")
        
        print(f"\n📊 Global Feature Importance Ranking:")
        print(f"─" * 70)
        for i, (feature_name, importance) in enumerate(test_result['global_feature_ranking'][:15], 1):
            print(f"  {i:2d}. {feature_name[:45]:.<45} {importance:.6f}")
        
        # Save model if requested
        if args.save_model:
            import pickle
            import os
            
            save_data = {
                'surrogate_model': surrogate_model,
                'feature_names': feature_names,
                'scaler': scaler,
                'ht': ht,
                'training_metrics': {
                    'train_fidelity': train_fidelity,
                    'training_data_size': len(X_combined),
                    'num_adversarial_examples': num_adversarial_examples,
                    'successful_points': successful_points,
                    'total_sample_points': total_sample_points,
                    'training_strategy': 'adversarial_only'
                },
                'test_metrics': test_result
            }
            
            os.makedirs(os.path.dirname(args.save_model) if os.path.dirname(args.save_model) else '.', exist_ok=True)
            with open(args.save_model, 'wb') as f:
                pickle.dump(save_data, f)
            print(f"\n💾 Global surrogate model saved to: {args.save_model}")
            
    else:
        print("❌ Failed to generate global surrogate model")

if __name__ == "__main__":
    main() 