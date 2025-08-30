import json
import os
import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from rdt import HyperTransformer
from datasets import load_dataset
from fscs import fscs_algorithm
import models
from datasets import load_dataset
from pytorch_tabnet.tab_model import TabNetClassifier

'''
# Fetch dataset
adult = fetch_ucirepo(id=2)
credit = fetch_ucirepo(id=350)

# adult Data (as pandas dataframes)

#X = adult.data.features
#y = adult.data.targets['income'].str.strip('.')
#y = (y == '>50K').astype(int)

X = credit.data.features
y = credit.data.targets
y = (y == '1').astype(int)

# Clean data
X = X.replace('?', np.nan).dropna()
y = y[X.index]

# Set up HyperTransformer for data processing
ht = HyperTransformer()
ht.detect_initial_config(data=X)
ht.fit(X)

# Transform data to numeric space
X_transformed = ht.transform(X)
X_transformed_np = X_transformed.values
'''
# Train-test split in transformed space
X, X_train, X_test, y_train, y_test, col_names, scaler, ht, num_classes = load_dataset('mushroom', test_size=0.2, random_state=42)

# Convert to tensors
X_train_t = torch.FloatTensor(X_train)
y_train_t = torch.LongTensor(y_train)
X_test_t = torch.FloatTensor(X_test)
y_test_t = torch.LongTensor(y_test)

# Dimensions
input_dim = X_train.shape[1]
latent_dim = 64
batch_size = 128
tau = 2.0
alpha = 0.4
beta = 0.6
lambda_kd = 2.0
lambda_adv = 0.2
lambda_b = 3.0
lambda_h = 3.0
lambda_div = 1.05
max_replay = 1000

def log_results(teacher_model, student_model, teacher_epoch, acc_t, acc_s, agreement, samples, boundary_pct=None):
    # save in a json file
    # make it more presentable
    
    results = {
        'teacher_model': str(teacher_model),
        'student_model': str(student_model),
        'epoch': teacher_epoch,
        'warm_up_samples': samples,
        'selected_near_boundary': boundary_pct,
        'teacher_accuracy': acc_t,
        'student_accuracy': acc_s,
        'agreement': agreement,
    }

    if os.path.exists('train_log_mushroom.json'):
        try:
            with open('train_log_mushroom.json', 'r') as f:
                existing_data = json.load(f)
            # If existing data is not a list, convert it to a list
            if not isinstance(existing_data, list):
                existing_data = [existing_data]
        except (json.JSONDecodeError, FileNotFoundError):
            existing_data = []
    else:
        existing_data = []
    
    # Append new data
    existing_data.append(results)
    
    # Save updated data
    with open('train_log_mushroom.json', 'w') as f:
        json.dump(existing_data, f, indent=2)

def general_log(log_dict):
    if os.path.exists('general_log.json'):
        try:
            with open('general_log.json', 'r') as f:
                existing_data = json.load(f)
            # If existing data is not a list, convert it to a list
            if not isinstance(existing_data, list):
                existing_data = [existing_data]
        except (json.JSONDecodeError, FileNotFoundError):
            existing_data = []
    else:
        existing_data = []
    
    # Append new data
    existing_data.append(log_dict)
    
    # Save updated data
    with open('general_log.json', 'w') as f:
        json.dump(existing_data, f, indent=2)

# Define models
class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),  # Add dropout
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )
        self._initialize_weights()  # Add this
    
    def _initialize_weights(self):  # Add this method
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.model(x)

class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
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
            nn.Linear(latent_dim, 256),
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
            
            nn.Linear(256, input_dim),
            nn.Tanh()  # Add this to bound outputs
        )
        self._initialize_weights()  # Add this
    
    def _initialize_weights(self):  # Add this method
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, z):
        return self.net(z)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(2, 64),
            nn.LeakyReLU(0.2),  # Changed from ReLU
            nn.Dropout(0.2),    # Add dropout
            nn.Linear(64, 32),  # Add layer
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),   # Changed from 64 to 32
            nn.Sigmoid()
        )
        self._initialize_weights()  # Add this

    def _initialize_weights(self):  # Add this method
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.model(x)

# Train teacher
teacher = Teacher().to('cpu')
criterion = nn.CrossEntropyLoss()
opt_teacher = optim.Adam(teacher.parameters(), lr=0.001)
train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

for epoch in range(20):
    print(f"Epoch {epoch+1}/20")
    for x_b, y_b in train_loader:
        out = teacher(x_b)
        loss = criterion(out, y_b)
        opt_teacher.zero_grad()
        loss.backward()
        opt_teacher.step()

# Evaluate teacher
with torch.no_grad():
    pred_t = teacher(X_test_t).argmax(1).numpy()
    acc_t = accuracy_score(y_test, pred_t)
    print(f"Teacher accuracy: {acc_t}")

# Stage 0: ART Warm-Start
def generate_random_tabular(n_samples, df_original):
    random_df = pd.DataFrame()
    for col in df_original.columns:
        if pd.api.types.is_numeric_dtype(df_original[col]):
            min_v, max_v = df_original[col].min(), df_original[col].max()
            random_df[col] = np.array(fscs_algorithm(num_candidates=n_samples, n_features=1,
                                             min_array=[min_v], max_array=[max_v])).flatten()
        else:
            unique = df_original[col].unique()
            random_df[col] = np.random.choice(unique, n_samples)
    return random_df
warm_up_samples = 1000
X_ART_df = generate_random_tabular(warm_up_samples, X) # there was X before
X_ART_transformed = ht.transform(X_ART_df).values
X_ART_t = torch.FloatTensor(X_ART_transformed)

with torch.no_grad():
    out_art = teacher(X_ART_t)
    p_T_art = nn.Softmax(dim=1)(out_art)
    max_p_art, predicted_class = p_T_art.max(1)
    mask = (max_p_art >= alpha) & (max_p_art <= beta)
    # print probabilities with classes
    for i in range(len(max_p_art)):
        if mask[i]:
            print(f"Sample {i}: Class {predicted_class[i]}, Probability {max_p_art[i]}")
    B0 = X_ART_transformed[mask.numpy()]
# percentage of samples kept
near_boundary_pct = len(B0) / warm_up_samples * 100
print(f"Percentage of warm-up samples kept: {near_boundary_pct:.2f}%")

# Warm-up student on B0
student = models.MLP(input_dim, 2).to('cpu')
#print('student model:', student)
opt_student = optim.Adam(student.parameters(), lr=0.001)
B0_t = torch.FloatTensor(B0)

for epoch in range(50):
    out_t = teacher(B0_t)
    out_s = student(B0_t)
    p_t = nn.Softmax(dim=1)(out_t / tau)
    p_s = nn.Softmax(dim=1)(out_s / tau)
    loss_kd = nn.KLDivLoss(reduction='batchmean')(p_s.log(), p_t)
    opt_student.zero_grad()
    loss_kd.backward()
    opt_student.step()
initial_agreement = np.mean(student(X_test_t).argmax(1).numpy() == pred_t)
print(f"Initial student-teacher agreement after warm-up: {initial_agreement:.4f}")
# Initialize replay bank
B = B0.copy()

# Stage 1: Adversarial Distillation
generator = Generator()
disc = Discriminator()
opt_g = optim.Adam(generator.parameters(), lr=0.0001, betas=(0.5, 0.999), weight_decay=1e-5)
opt_d = optim.Adam(disc.parameters(), lr=0.0001, betas=(0.5, 0.999), weight_decay=1e-5)
opt_s = optim.Adam(student.parameters(), lr=0.0005, weight_decay=1e-5)

kl_loss = nn.KLDivLoss(reduction='batchmean')
softmax = nn.Softmax(dim=1)

def clip_gradients(model, max_norm=1.0):
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

for it in range(1000):
    # Update discriminator
    z_d = torch.randn(batch_size, latent_dim)
    x_g_d = generator(z_d)
    
    # Mix with replay
    if len(B) > 0:
        replay_idx = np.random.choice(len(B), min(batch_size // 2, len(B)))
        x_replay = torch.FloatTensor(B[replay_idx])
        x_batch = torch.cat((x_replay, x_g_d[:batch_size // 2]), 0)
    else:
        x_batch = x_g_d

    out_t = teacher(x_batch)
    out_s = student(x_batch)
    y_t = disc(out_t)
    y_s = disc(out_s)
    loss_d = - (torch.log(y_t + 1e-8) + torch.log(1 - y_s + 1e-8)).mean()
    opt_d.zero_grad()
    loss_d.backward()
    clip_gradients(disc, 1.0)  # Add this line
    opt_d.step()

    # Update student---------------------------------------------------------
    z_s = torch.randn(batch_size, latent_dim)
    x_g_s = generator(z_s)
    out_t_g = teacher(x_g_s)
    out_s_g = student(x_g_s)
    p_t_g = softmax(out_t_g / tau)
    p_s_g = softmax(out_s_g / tau)
    eps = 1e-8  # Add epsilon
    p_s_g_log = torch.log(p_s_g + eps)  # Add epsilon to prevent log(0)
    l_kd = kl_loss(p_s_g_log, p_t_g)
    y_s_g = disc(out_s_g)
    l_adv = - torch.log(y_s_g + 1e-8).mean()
    l_s = lambda_kd * l_kd + lambda_adv * l_adv
    opt_s.zero_grad()
    l_s.backward()
    clip_gradients(student, 1.0)  # Add this line
    opt_s.step()
    if it % 100 == 0:
        # make dictionalry of probalities
        prob_dict = {}
        for i in range(len(p_t_g)):
            prob_dict[i] = p_t_g[i].detach().numpy().tolist()
        general_log({'iteration': it, 'probabilities': prob_dict})

    # Update generator-----------------------------------------------------------------------
    z_g = torch.randn(batch_size, latent_dim)
    x_g_gen = generator(z_g)
    
    # Add small noise for diversity
    noise = torch.randn_like(x_g_gen) * 0.01
    x_g_gen = x_g_gen + noise
    
    out_t_gen = teacher(x_g_gen)
    out_s_gen = student(x_g_gen)
    p_t_gen = softmax(out_t_gen)
    p_s_gen = softmax(out_s_gen)
    
    # Multiple loss components
    max_p_gen = p_t_gen.max(1)[0]
    l_bdry = (max_p_gen - 0.5).pow(2).mean()
    
    eps = 1e-8  # Add epsilon
    kl = kl_loss(torch.log(p_s_gen + eps), p_t_gen)  # Add epsilon
    l_hard = kl  # Remove negative sign (was -kl)
    
    # Diversity losses
    diversity_loss = -torch.pdist(x_g_gen).mean() if batch_size > 1 else torch.tensor(0.0)
    feature_var_loss = -x_g_gen.var(dim=0).mean()
    
    # Combined generator loss
    l_g = (lambda_b * l_bdry + 
           lambda_h * l_hard + 
           lambda_div * diversity_loss + 
           0.02 * feature_var_loss)
    
    opt_g.zero_grad()
    l_g.backward()
    clip_gradients(generator, 1.0)  # Add this line
    opt_g.step()
    #--------------------------------------------------------------------------------------------
    if it % 100 == 0:
        # Check for NaN values
        if torch.isnan(l_g) or torch.isnan(l_s) or torch.isnan(loss_d):
            print(f"NaN detected at iteration {it}! Breaking...")
            break
        
        # Your existing logging code...
        prob_std = p_t_gen.max(1)[0].std().item()
        feature_std = x_g_gen.std(dim=0).mean().item()
        print(f"Iter {it}: L_G = {l_g.item():.4f}, L_S = {l_s.item():.4f}, L_D = {loss_d.item():.4f}")
        print(f"Iter {it}: Prob std: {prob_std:.6f}, Feature std: {feature_std:.6f}")
    
    # Update replay bank (simple FIFO cap)
    with torch.no_grad():
        z_replay = torch.randn(batch_size, latent_dim)
        x_g_replay = generator(z_replay)
        B = np.vstack((B, x_g_replay.numpy()))[-max_replay:]
        # calculate near-boundary samples in B
        out_B = teacher(torch.FloatTensor(B))
        p_T_B = nn.Softmax(dim=1)(out_B)
        max_p_B, predicted_class = p_T_B.max(1)
        mask_B = (max_p_B >= alpha) & (max_p_B <= beta)
        B_bdry = B[mask_B.numpy()]

    # Curriculum: Tighten band gradually
    # Curriculum: Tighten band gradually
    """
    if it % 100 == 0 and beta > 0.52:
        beta -= 0.01
        alpha += 0.01  # Also tighten alpha upwards
"""
    if it % 100 == 0:
        print(f"Iter {it}: L_G = {l_g.item()}, L_S = {l_s.item()}, L_D = {loss_d.item()}")
        print('Boundary samples percentage in B:', len(B_bdry) / len(B) * 100 if len(B) > 0 else 0)
        #print(max_p_B, predicted_class)

    

# Final evaluation
with torch.no_grad():
    pred_s = student(X_test_t).argmax(1).numpy()
    pred_t = teacher(X_test_t).argmax(1).numpy()

    # calculate fidelity
    fidelity = np.mean(pred_s == pred_t)

    acc_s = accuracy_score(y_test, pred_s)
    print(f"Student accuracy: {acc_s}")
    print(f"Fidelity: {fidelity}")
    log_results("4-layer-NN", "MLP", teacher_epoch=20, acc_t=acc_t, acc_s=acc_s,
                 agreement=fidelity, samples=warm_up_samples, boundary_pct=near_boundary_pct)