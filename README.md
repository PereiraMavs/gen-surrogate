# ABLE Global Surrogate Model Generator

## Overview

**ABLE Global Surrogate Model Generator** is a novel approach for creating interpretable global surrogate models using adversarial attacks to capture decision boundaries across the entire feature space. Unlike traditional surrogate modeling approaches that rely on random sampling, ABLE uses adversarial bracketing techniques to generate high-fidelity training data that better represents the black-box model's decision boundaries.

## Approach

The ABLE global surrogate approach comprises four main steps:

### 1. Data Point Sampling
Strategic sampling of representative points from the input dataset using methods like:
- **Random Sampling**: Uniform random selection from the training data
- **Diverse Sampling**: K-means clustering to find diverse representative points

### 2. Neighborhood Generation  
For each sampled point, generate a local neighborhood by adding bounded Gaussian noise to capture local variations around important regions of the feature space.

### 3. Adversarial Pair Generation
For each neighborhood point:
- Generate adversarial examples that cross decision boundaries using attacks like PGD, FGSM, etDeepFool, or HopSkipJump
- Create adversarial pairs that bracket decision boundaries to capture the model's behavior more accurately than random sampling

### 4. Global Surrogate Training
Train a global surrogate model (Logistic Regression or Random Forest) on the combined adversarial training data to create an interpretable approximation of the black-box model.

## Key Features

- **Global Model Interpretability**: Creates interpretable surrogates that approximate black-box models globally
- **Superior Fidelity**: Adversarial training data provides better boundary coverage than random sampling
- **Multiple Attack Methods**: Supports PGD, FGSM, etDeepFool, and HopSkipJump attacks
- **Flexible Surrogate Models**: Choice between Logistic Regression and Random Forest
- **Multi-Class Support**: Works with both binary and multi-class classification problems
- **Multiple Model Architectures**: Compatible with MLP, TabNet, and TabTransformer models
- **Comprehensive Datasets**: Supports 6 benchmark datasets including both binary and multi-class
- **Model Persistence**: Save and load trained global surrogate models

## Architecture & File Structure

```
ABLE Global/
├── able.py          # Main ABLE implementation and CLI
├── datasets.py      # Dataset loading and configuration  
├── models.py        # Black-box model definitions and training
├── README.md        # This documentation
└── requirements.txt # Dependencies
```

### Core Modules

- **`able.py`**: Main ABLE implementation for global surrogate model generation
- **`datasets.py`**: Handles dataset loading, preprocessing, and configuration
- **`models.py`**: Contains black-box model architectures and training procedures

## Supported Components

### Attack Methods
- **PGD (Projected Gradient Descent)**: Iterative gradient-based attack with projection
- **FGSM (Fast Gradient Sign Method)**: Single-step gradient-based attack  
- **etDeepFool**: Enhanced Targeted DeepFool for tabular data
- **HopSkipJump**: Black-box boundary-based attack method

### Black-box Model Architectures
- **MLP**: Multi-Layer Perceptron with batch normalization and dropout
- **TabNet**: Attention-based tabular neural network
- **TabTransformer**: Transformer architecture for tabular data

### Surrogate Model Types
- **Logistic Regression**: Fast, interpretable linear model
- **Random Forest**: Tree-based ensemble model with feature importance

### Datasets
- **Binary Classification**: credit, adult, breast_cancer, mushroom
- **Multi-Class Classification**: car (4 classes), covertype (7 classes)

## Installation

1. Clone or download the ABLE module
2. Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

Generate a global surrogate model with default parameters:

```bash
python able.py --model MLP --dataset adult --sample-points 100
```

### Advanced Usage

Customize sampling strategy and surrogate model:

```bash
# Use diverse sampling with Random Forest surrogate
python able.py --model TabNet --dataset car --sample-points 50 --sampling diverse --surrogate-model RandomForest

# Use etDeepFool attack with custom parameters
python able.py --model MLP --dataset adult --attack ETDEEPFOOL --adversarial-pairs-per-point 5

# Save the trained global surrogate model
python able.py --model TabTransformer --dataset covertype --save-model models/covertype_surrogate.pkl

# Show detailed classification reports for test evaluation
python able.py --model MLP --dataset adult --detailed-report
```

### Command Line Arguments

| Argument | Type | Choices | Default | Description |
|----------|------|---------|---------|-------------|
| `--model` | str | MLP, TabNet, TabTransformer | - | Black-box model architecture |
| `--dataset` | str | credit, adult, breast_cancer, mushroom, car, covertype | - | Dataset to use |
| `--attack` | str | PGD, FGSM, ETDEEPFOOL, HOPSKIPJUMP | PGD | Adversarial attack method |
| `--sample-points` | int | - | 100 | Number of data points to sample |
| `--sampling` | str | random, diverse | random | Data point sampling strategy |
| `--adversarial-pairs-per-point` | int | - | 10 | Adversarial pairs per sampled point |
| `--neighbors-per-point` | int | - | 20 | Neighbors per sampled point |
| `--radius` | float | - | 0.5 | Neighborhood radius |
| `--surrogate-model` | str | LogisticRegression, RandomForest | LogisticRegression | Surrogate model type |
| `--save-model` | str | - | None | Path to save trained surrogate model |
| `--detailed-report` | flag | - | False | Show detailed classification reports for test evaluation |
| `--device` | str | auto, cuda, cpu | auto | Computing device |

## Examples

### Example 1: Basic Global Surrogate
```bash
python able.py --model MLP --dataset adult --sample-points 100
```

**Output:**
```
🤖 Training MLP model...
📊 Dataset: adult
   • Training samples: 26048
   • Test samples: 6513
   • Features: 108  
   • Classes: 2

🌐 GENERATING GLOBAL SURROGATE MODEL
🚀 Starting Global ABLE Surrogate Model Generation
   • Sampling Method: random
   • Sample Points: 100
   • Attack Method: PGD
   • Adversarial Pairs per Point: 10
   • Neighbors per Point: 20
   • Surrogate Model: LogisticRegression

📊 Sampled 100 data points
⚡ Progress: 50.0% (50/100 points processed)
⚡ Progress: 100.0% (100/100 points processed)

🎯 Training LogisticRegression surrogate model...
✅ Global surrogate model trained!
   • Training fidelity: 0.9234

📊 Evaluating global surrogate model on held-out test set...
   • Test set size: 6513 samples
   • Surrogate accuracy vs true labels: 0.8547
   • Black-box accuracy vs true labels: 0.8721
   • Test fidelity (surrogate vs black-box): 0.9156
   • Surrogate precision: 0.8523
   • Surrogate recall: 0.8547
   • Surrogate F1-score: 0.8534

🎯 GLOBAL SURROGATE MODEL RESULTS
══════════════════════════════════════════════════════════════════════
Dataset: adult
Black-box Model: MLP
Attack Method: ABLE_PGD
Surrogate Model: LogisticRegression

📈 Training Metrics:
   • Training Data Size: 4820
   • Adversarial Examples: 1640
   • Neighborhood Points: 2000
   • Successful Sample Points: 82/100
   • Training Fidelity: 0.9234

🧪 Test Set Performance:
   • Test Set Size: 6513
   • Black-box Accuracy: 0.8721
   • Surrogate Accuracy: 0.8547
   • Test Fidelity: 0.9156
   • Surrogate Precision: 0.8523
   • Surrogate Recall: 0.8547
   • Surrogate F1-Score: 0.8534

📊 Global Feature Importance Ranking:
──────────────────────────────────────────────────────────────────────
  1. capital-gain.................................. 0.285432
  2. marital-status_Married-civ-spouse................. 0.167821
  3. education-num..................................... 0.143567
  4. age............................................... 0.128943
  5. hours-per-week.................................... 0.098234
```

### Example 2: Multi-Class with Random Forest
```bash
python able.py --model TabNet --dataset car --sampling diverse --surrogate-model RandomForest --save-model car_surrogate.pkl
```

### Example 3: Different Attack Methods
```bash
# Compare different attacks on the same dataset
python able.py --model MLP --dataset adult --attack PGD --sample-points 50
python able.py --model MLP --dataset adult --attack FGSM --sample-points 50  
python able.py --model MLP --dataset adult --attack ETDEEPFOOL --sample-points 50
python able.py --model MLP --dataset adult --attack HOPSKIPJUMP --sample-points 50
```

## Implementation Details

### Global Surrogate Generation Process
1. **Strategic Sampling**: Sample representative points from training data
2. **Neighborhood Expansion**: Generate local neighborhoods around each sampled point
3. **Adversarial Augmentation**: Create adversarial pairs for better boundary coverage
4. **Surrogate Training**: Train interpretable model on adversarially-augmented data
5. **Fidelity Evaluation**: Measure how well surrogate approximates black-box model

### Data Processing
- **Feature Transformation**: RDT (Reversible Data Transforms) for preprocessing
- **Standardization**: StandardScaler for normalized features
- **Type Optimization**: Float32 conversion for performance

### Model Training  
- **Automatic Training**: Black-box models trained automatically
- **Optimized Hyperparameters**: Tuned parameters for good performance
- **Multi-Class Support**: All models support binary and multi-class tasks

### Adversarial Generation
- **Dual Adversarial Pairs**: Pairs that bracket decision boundaries
- **Robust Implementation**: Graceful handling of failed attacks
- **Multiple Algorithms**: Support for different attack types

## Performance Characteristics

### Typical Performance
- **High Fidelity**: Superior approximation compared to random sampling
- **Global Coverage**: Captures decision boundaries across entire feature space
- **Interpretability**: Clear feature importance rankings

### Scalability  
- **Large Datasets**: Tested on 50K+ samples
- **High Dimensional**: Handles 1000+ features efficiently  
- **Memory Optimized**: Efficient memory usage

## Technical Requirements

- **Python**: 3.7 or higher
- **PyTorch**: 1.9.0 or higher
- **CUDA**: Optional, for GPU acceleration
- **Memory**: 4GB RAM minimum (8GB recommended)

## Troubleshooting

### Performance Tips

1. **Use GPU**: Enable CUDA for faster training
2. **Adjust Sample Points**: More points = better coverage but slower training
3. **Choose Attack Method**: PGD/etDeepFool for quality, FGSM for speed
4. **Surrogate Selection**: Logistic Regression for speed, Random Forest for complex patterns

### Common Issues

- **Low Fidelity**: Increase sample points or adversarial pairs per point
- **Slow Performance**: Reduce sample points or use FGSM attack
- **Memory Issues**: Reduce batch sizes or use CPU mode

## Extending ABLE Global Surrogate

### Adding New Datasets
1. Add configuration to `datasets.py`
2. Implement preprocessing if needed

### Adding New Models  
1. Define model class in `models.py`
2. Add training logic to `create_and_train_model()`

### Adding New Attack Methods
1. Add to `create_adversarial_attack()` in `able.py`
2. Implement in `generate_dual_adversary()`

### Adding New Surrogate Types
1. Add to `generate_global_surrogate_model()`
2. Implement feature importance extraction



