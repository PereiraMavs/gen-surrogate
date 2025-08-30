import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import itertools
from datetime import datetime
import os
import sys

# Add the current directory to path for imports
sys.path.append('.')

class WeightOptimizer:
    def __init__(self, base_config, data_config):
        self.base_config = base_config
        self.data_config = data_config
        self.results = []
        self.best_config = None
        self.best_fidelity = 0.0
        
    def grid_search(self, param_grid, target_fidelity=0.90, max_experiments=50):
        """
        Perform grid search over hyperparameter combinations
        """
        print(f"Starting grid search with target fidelity: {target_fidelity}")
        
        # Generate all combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        combinations = list(itertools.product(*param_values))
        
        # Limit experiments if too many combinations
        if len(combinations) > max_experiments:
            indices = np.random.choice(len(combinations), max_experiments, replace=False)
            combinations = [combinations[i] for i in indices]
        
        print(f"Testing {len(combinations)} combinations...")
        
        for i, combo in enumerate(combinations):
            config = self.base_config.copy()
            
            # Update config with current combination
            for param_name, value in zip(param_names, combo):
                config[param_name] = value
            
            print(f"\nExperiment {i+1}/{len(combinations)}")
            print(f"Config: {dict(zip(param_names, combo))}")
            
            # Run experiment with DIFFERENT seeds for each experiment
            result = self.run_experiment(config, experiment_id=i)
            
            # Store result
            result['config'] = dict(zip(param_names, combo))
            result['experiment_id'] = i + 1
            self.results.append(result)
            
            # Update best config
            if result['fidelity'] > self.best_fidelity:
                self.best_fidelity = result['fidelity']
                self.best_config = config.copy()
            
            print(f"Fidelity: {result['fidelity']:.4f}, Boundary%: {result['boundary_pct']:.2f}, Student Acc: {result['student_accuracy']:.4f}")
        
        return self.analyze_results()
    
    def run_experiment(self, config, experiment_id=0):
        """
        Run a single KDART experiment with given configuration
        """
        # FIXED: Use different seeds for each experiment
        seed = 42 + experiment_id * 100
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # Extract weights from config
        lambda_kd = config['lambda_kd']
        lambda_adv = config['lambda_adv'] 
        lambda_b = config['lambda_b']
        lambda_h = config['lambda_h']
        alpha = config['alpha']
        beta = config['beta']
        
        try:
            result = self.run_kdart_experiment(
                lambda_kd=lambda_kd,
                lambda_adv=lambda_adv,
                lambda_b=lambda_b,
                lambda_h=lambda_h,
                alpha=alpha,
                beta=beta,
                max_iterations=500,  # Increased iterations
                seed=seed
            )
            return result
        except Exception as e:
            print(f"Error in experiment: {e}")
            import traceback
            traceback.print_exc()
            return {
                'fidelity': 0.0,
                'student_accuracy': 0.0,
                'boundary_pct': 0.0,
                'error': str(e)
            }
    
    def run_kdart_experiment(self, lambda_kd, lambda_adv, lambda_b, lambda_h, alpha, beta, max_iterations=500, seed=42):
        """
        Proper KDART training for hyperparameter search
        """
        import models
        
        # Get data from data_config
        X_train_t = self.data_config['X_train_t']
        X_test_t = self.data_config['X_test_t']
        y_train_t = self.data_config['y_train_t']
        y_test = self.data_config['y_test']
        input_dim = self.data_config['input_dim']
        
        # Define model classes
        class Teacher(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Sequential(
                    nn.Linear(input_dim, 128),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(64, 32),
                    nn.ReLU(),
                    nn.Linear(32, 2)
                )
            
            def forward(self, x):
                return self.model(x)
        
        class Generator(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(64, 256),
                    nn.LeakyReLU(0.2),
                    nn.BatchNorm1d(256),
                    nn.Dropout(0.2),
                    nn.Linear(256, 512),
                    nn.LeakyReLU(0.2),
                    nn.BatchNorm1d(512),
                    nn.Dropout(0.2),
                    nn.Linear(512, 256),
                    nn.LeakyReLU(0.2),
                    nn.BatchNorm1d(256),
                    nn.Linear(256, input_dim)
                )
            
            def forward(self, z):
                return self.net(z)
        
        class Discriminator(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Sequential(
                    nn.Linear(2, 64),
                    nn.ReLU(),
                    nn.Linear(64, 1),
                    nn.Sigmoid()
                )
            
            def forward(self, x):
                return self.model(x)
        
        # Initialize models with proper weight initialization
        def init_weights(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0)
        
        teacher = Teacher().to('cpu')
        teacher.apply(init_weights)
        
        # FIXED: Proper teacher training
        criterion = nn.CrossEntropyLoss()
        opt_teacher = torch.optim.Adam(teacher.parameters(), lr=0.001)
        
        # Train teacher properly
        print(f"Training teacher...")
        for epoch in range(15):  # More epochs
            # Use full training data, not just subset
            indices = torch.randperm(len(X_train_t))
            total_loss = 0
            num_batches = 0
            
            for i in range(0, len(X_train_t), 256):  # Batch size 256
                batch_indices = indices[i:i+256]
                x_batch = X_train_t[batch_indices]
                y_batch = y_train_t[batch_indices]
                
                out = teacher(x_batch)
                loss = criterion(out, y_batch)
                opt_teacher.zero_grad()
                loss.backward()
                opt_teacher.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            if epoch % 5 == 0:
                avg_loss = total_loss / num_batches
                print(f"  Teacher Epoch {epoch}: Loss = {avg_loss:.4f}")
        
        # Initialize other models
        student = models.MLP(input_dim, 2).to('cpu')
        student.apply(init_weights)
        generator = Generator()
        generator.apply(init_weights)
        disc = Discriminator()
        disc.apply(init_weights)
        
        # FIXED: Stage 0 - ART Warm-start
        print("Generating boundary samples for warm-start...")
        warm_up_samples = 2000
        
        # Generate random samples
        random_samples = np.random.randn(warm_up_samples, input_dim)
        random_samples_t = torch.FloatTensor(random_samples)
        
        # Find boundary samples
        with torch.no_grad():
            out_art = teacher(random_samples_t)
            p_T_art = nn.Softmax(dim=1)(out_art)
            max_p_art, _ = p_T_art.max(1)
            mask = (max_p_art >= alpha) & (max_p_art <= beta)
            B0 = random_samples[mask.numpy()]
        
        print(f"Found {len(B0)} boundary samples ({len(B0)/warm_up_samples*100:.1f}%)")
        
        # Student warm-up on boundary samples
        if len(B0) > 10:
            print("Warming up student...")
            B0_t = torch.FloatTensor(B0)
            opt_student_warmup = torch.optim.Adam(student.parameters(), lr=0.001)
            
            for epoch in range(20):
                out_t = teacher(B0_t)
                out_s = student(B0_t)
                p_t = nn.Softmax(dim=1)(out_t / 2.0)
                p_s = nn.Softmax(dim=1)(out_s / 2.0)
                loss_kd = nn.KLDivLoss(reduction='batchmean')(p_s.log(), p_t)
                opt_student_warmup.zero_grad()
                loss_kd.backward()
                opt_student_warmup.step()
        
        # Initialize optimizers for main training
        opt_g = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(disc.parameters(), lr=0.0001, betas=(0.5, 0.999))
        opt_s = torch.optim.Adam(student.parameters(), lr=0.001)
        
        kl_loss = torch.nn.KLDivLoss(reduction='batchmean')
        softmax = torch.nn.Softmax(dim=1)
        
        # Initialize replay bank with boundary samples
        B = B0 if len(B0) > 0 else np.random.randn(100, input_dim)
        batch_size = 64
        latent_dim = 64
        tau = 2.0
        
        print(f"Starting main training with {len(B)} samples in replay bank...")
        
        # Main training loop
        for it in range(max_iterations):
            try:
                # Update discriminator
                z_d = torch.randn(batch_size, latent_dim)
                x_g_d = generator(z_d)
                
                if len(B) > batch_size//2:
                    replay_idx = np.random.choice(len(B), min(batch_size//2, len(B)), replace=False)
                    x_replay = torch.FloatTensor(B[replay_idx])
                    x_batch = torch.cat((x_replay, x_g_d[:batch_size//2]), 0)
                else:
                    x_batch = x_g_d
                
                out_t = teacher(x_batch)
                out_s = student(x_batch)
                y_t = disc(out_t)
                y_s = disc(out_s)
                loss_d = -(torch.log(y_t + 1e-8) + torch.log(1 - y_s + 1e-8)).mean()
                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()
                
                # Update student
                z_s = torch.randn(batch_size, latent_dim)
                x_g_s = generator(z_s)
                out_t_g = teacher(x_g_s)
                out_s_g = student(x_g_s)
                p_t_g = softmax(out_t_g / tau)
                p_s_g = softmax(out_s_g / tau)
                l_kd = kl_loss(p_s_g.log(), p_t_g)
                y_s_g = disc(out_s_g)
                l_adv = -torch.log(y_s_g + 1e-8).mean()
                l_s = lambda_kd * l_kd + lambda_adv * l_adv
                opt_s.zero_grad()
                l_s.backward()
                opt_s.step()
                
                # Update generator
                z_g = torch.randn(batch_size, latent_dim)
                x_g_gen = generator(z_g)
                
                out_t_gen = teacher(x_g_gen)
                out_s_gen = student(x_g_gen)
                p_t_gen = softmax(out_t_gen)
                p_s_gen = softmax(out_s_gen)
                
                max_p_gen = p_t_gen.max(1)[0]
                l_bdry = (max_p_gen - 0.5).pow(2).mean()
                
                kl = kl_loss(p_s_gen.log(), p_t_gen)
                l_hard = kl  # Positive for agreement
                
                l_g = lambda_b * l_bdry + lambda_h * l_hard
                opt_g.zero_grad()
                l_g.backward()
                opt_g.step()
                
                # Update replay bank
                if it % 25 == 0:
                    z_replay = torch.randn(batch_size, latent_dim)
                    x_g_replay = generator(z_replay)
                    B = np.vstack((B, x_g_replay.detach().numpy()))[-1000:]
                
                # Progress indicator
                if it % 100 == 0:
                    print(f"  Iteration {it}/{max_iterations}")
                    
            except Exception as e:
                print(f"Error at iteration {it}: {e}")
                continue
        
        # Final evaluation
        print("Final evaluation...")
        with torch.no_grad():
            pred_s = student(X_test_t).argmax(1).numpy()
            pred_t = teacher(X_test_t).argmax(1).numpy()
            
            fidelity = np.mean(pred_s == pred_t)
            student_accuracy = np.mean(pred_s == y_test.numpy())
            
            # Calculate boundary percentage
            if len(B) > 0:
                out_B = teacher(torch.FloatTensor(B))
                p_T_B = torch.nn.Softmax(dim=1)(out_B)
                max_p_B = p_T_B.max(1)[0]
                mask_B = (max_p_B >= alpha) & (max_p_B <= beta)
                boundary_pct = mask_B.float().mean().item() * 100
            else:
                boundary_pct = 0.0
        
        return {
            'fidelity': float(fidelity),
            'student_accuracy': float(student_accuracy),
            'boundary_pct': float(boundary_pct)
        }
    
    def analyze_results(self):
        """
        Analyze results and find optimal configurations
        """
        if not self.results:
            return {}
        
        # Sort by fidelity
        sorted_results = sorted(self.results, key=lambda x: x.get('fidelity', 0), reverse=True)
        
        # Find configurations achieving target fidelity
        high_fidelity = [r for r in sorted_results if r.get('fidelity', 0) >= 0.90]
        
        analysis = {
            'total_experiments': len(self.results),
            'best_fidelity': max(r.get('fidelity', 0) for r in self.results),
            'best_config': self.best_config,
            'top_5_configs': sorted_results[:5],
            'high_fidelity_configs': high_fidelity[:10],
            'avg_fidelity': np.mean([r.get('fidelity', 0) for r in self.results]),
            'fidelity_std': np.std([r.get('fidelity', 0) for r in self.results]),
            'boundary_pct_avg': np.mean([r.get('boundary_pct', 0) for r in self.results]),
            'boundary_pct_std': np.std([r.get('boundary_pct', 0) for r in self.results]),
            'recommendations': self.generate_recommendations(high_fidelity)
        }
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(f'weight_optimization_results_{timestamp}.json', 'w') as f:
            json.dump(analysis, f, indent=2, default=str)
        
        return analysis
    
    def generate_recommendations(self, high_fidelity_configs):
        """
        Generate weight recommendations based on successful configs
        """
        if not high_fidelity_configs:
            return "No configurations achieved target fidelity"
        
        # Extract successful parameters
        successful_params = {}
        for param in ['lambda_kd', 'lambda_adv', 'lambda_b', 'lambda_h', 'alpha', 'beta']:
            values = [config['config'][param] for config in high_fidelity_configs if param in config.get('config', {})]
            if values:
                successful_params[param] = {
                    'mean': float(np.mean(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'std': float(np.std(values))
                }
        
        return successful_params

def run_optimization():
    """
    Main function to run optimization
    """
    from ucimlrepo import fetch_ucirepo
    from sklearn.model_selection import train_test_split
    from rdt import HyperTransformer
    import pandas as pd
    
    # Prepare data
    print("Loading and preparing data...")
    adult = fetch_ucirepo(id=2)
    X = adult.data.features
    y = adult.data.targets['income'].str.strip('.')
    y = (y == '>50K').astype(int)
    
    # Clean data
    X = X.replace('?', np.nan).dropna()
    y = y[X.index]
    
    # Set up HyperTransformer
    ht = HyperTransformer()
    ht.detect_initial_config(data=X)
    ht.fit(X)
    
    # Transform data
    X_transformed = ht.transform(X)
    X_transformed_np = X_transformed.values
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X_transformed_np, y, test_size=0.2, random_state=42)
    
    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.LongTensor(y_train.values)
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.LongTensor(y_test.values)
    
    # Data configuration
    data_config = {
        'X_train_t': X_train_t,
        'X_test_t': X_test_t,
        'y_train_t': y_train_t,
        'y_test': y_test_t,
        'input_dim': X_transformed_np.shape[1]
    }
    
    # Base configuration
    base_config = {
        'input_dim': X_transformed_np.shape[1],
        'latent_dim': 64,
        'batch_size': 64,
        'tau': 2.0,
        'max_replay': 1000,
    }
    
    # Smaller search space for meaningful experiments
    param_grid = {
        'lambda_kd': [1.5, 2.0, 2.5],
        'lambda_adv': [0.2, 0.3, 0.5],
        'lambda_b': [0.5, 1.0, 1.5],
        'lambda_h': [1.0, 2.0, 3.0],
        'alpha': [0.3, 0.4],
        'beta': [0.6, 0.7],
    }
    
    optimizer = WeightOptimizer(base_config, data_config)
    results = optimizer.grid_search(param_grid, target_fidelity=0.90, max_experiments=15)
    
    print("\n" + "="*50)
    print("OPTIMIZATION RESULTS")
    print("="*50)
    print(f"Best fidelity achieved: {results['best_fidelity']:.4f}")
    print(f"Average fidelity: {results['avg_fidelity']:.4f} ± {results['fidelity_std']:.4f}")
    print(f"Average boundary %: {results['boundary_pct_avg']:.2f} ± {results['boundary_pct_std']:.2f}")
    print(f"Configs with 90%+ fidelity: {len(results['high_fidelity_configs'])}")
    
    if results['recommendations'] and isinstance(results['recommendations'], dict):
        print("\nRECOMMENDED WEIGHT RANGES:")
        for param, stats in results['recommendations'].items():
            print(f"{param}: {stats['mean']:.3f} ± {stats['std']:.3f} (range: {stats['min']:.3f}-{stats['max']:.3f})")
    
    print("\nTOP 5 CONFIGURATIONS:")
    for i, config in enumerate(results['top_5_configs'][:5]):
        print(f"{i+1}. Fidelity: {config['fidelity']:.4f}, Boundary: {config['boundary_pct']:.2f}%, Config: {config['config']}")
    
    return results

if __name__ == "__main__":
    results = run_optimization()