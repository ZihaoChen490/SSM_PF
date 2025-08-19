# Discrete Syntax-Tree Diffusion for D-PAD Models

This implementation adds discrete syntax-tree diffusion capabilities to your D-PAD IMF Tree models, inspired by the paper's approach of treating the tree structure as a grammar with local edit moves.

## Overview

The discrete diffusion system consists of:

1. **Tree Serialization**: Convert D-PAD tree to AST-like representation
2. **Discrete Edits**: Apply structural mutations (routing, SE weights, AR orders, etc.)
3. **Execution-Guided Denoiser**: Learn to reverse edits using forecast residuals and FFT features
4. **Anytime Search**: Alternate discrete tree edits with continuous leaf diffusion

## Key Components

### 1. TreeDiffusionMixin
Adds discrete diffusion capabilities to your `DPADIMFTree`:

```python
from src.arch.tree_diffusion import TreeDiffusionMixin, TreeEdit

# Your model now has these methods:
model.serialize()           # Convert tree to AST representation
model.apply_edit(edit)      # Apply discrete edit
model.cheap_score(batch)    # Quick evaluation score
```

### 2. TreeEdit Operations
Six types of discrete edits:

- **`route_flip`**: Flip routing for specific IMFs
- **`tau_jitter`**: Jitter Gumbel temperature
- **`se_permute`**: Permute SE weights
- **`se_reweight`**: Perturb SE weights
- **`head_swap`**: Swap leaf head type (AR/FF/DIFF)
- **`ar_order_jitter`**: Jitter AR order

### 3. TreeEditDenoiser
Learns to reverse edits using execution features:

```python
denoiser = TreeEditDenoiser(
    vocab_size=100,
    max_nodes=32,
    hidden_dim=384
)

# Inputs: AST tokens, residual features, FFT features
outputs = denoiser(ast_tokens, residual_feats, fft_feats)
# Outputs: edit type, node ID, arguments, value
```

### 4. Anytime Search Loop
Alternates discrete and continuous diffusion:

```python
best_model, best_score = anytime_search(
    model=model,
    denoiser=denoiser,
    batch=batch,
    max_iterations=10,
    discrete_steps=3,
    continuous_steps=5
)
```

## Usage Examples

### Basic Usage
```python
from src.arch.dpad_imf_tree import DPADIMFTree
from src.arch.tree_diffusion import TreeEdit, TreeEditDenoiser

# Create model (now has TreeDiffusionMixin)
model = DPADIMFTree(
    output_len=96,
    input_len=336,
    input_dim=7,
    num_levels=3,
    K_IMP=6
)

# Serialize tree structure
tree_state = model.serialize()

# Apply discrete edits
edit = TreeEdit("tau_jitter", "root", {"delta_tau": 0.1})
success = model.apply_edit(edit)

# Quick evaluation
score = model.cheap_score(batch)
```

### Training the Denoiser
```bash
# Train the tree edit denoiser
python train_tree_denoiser.py --mode train \
    --pred_len 96 \
    --context_len 336 \
    --input_dim 7 \
    --num_levels 3 \
    --K_IMP 6 \
    --epochs 100 \
    --batch_size 32 \
    --learning_rate 1e-4
```

### Testing Anytime Search
```bash
# Test the anytime search with discrete diffusion
python train_tree_denoiser.py --mode test \
    --pretrained_path ./checkpoints/model.pth \
    --denoiser_path ./checkpoints/denoiser_epoch_100.pth \
    --max_iterations 10 \
    --discrete_steps 3 \
    --continuous_steps 5
```

## Integration with Your Pipeline

### 1. Add to Existing Training
```python
# In your training loop, after each epoch:
if epoch % diffusion_interval == 0:
    # Run discrete diffusion search
    best_model, best_score = anytime_search(
        model=current_model,
        denoiser=trained_denoiser,
        batch=val_batch,
        max_iterations=5
    )
    
    # Update model if better
    if best_score < current_score:
        current_model.load_state_dict(best_model.state_dict())
```

### 2. Add to Model Building
```python
# In src/arch/exp_dynamight.py or similar:
def build_dpad_imf_tree_with_diffusion(args):
    model = DPADIMFTree(
        output_len=args.pred_len,
        input_len=args.context_len,
        input_dim=args.input_dim,
        num_levels=args.num_levels,
        K_IMP=args.K_IMP
    )
    
    # Add denoiser if using diffusion
    if args.use_discrete_diffusion:
        denoiser = TreeEditDenoiser(
            vocab_size=args.vocab_size,
            max_nodes=args.max_nodes,
            hidden_dim=args.hidden_dim
        )
        return model, denoiser
    
    return model
```

### 3. Configuration
Add to your Hydra config:

```yaml
# configs/exp/pretrain/train_ETTh1.yaml
model:
  type: dpad_imf_tree
  params:
    use_discrete_diffusion: true
    diffusion:
      enabled: true
      max_iterations: 10
      discrete_steps: 3
      continuous_steps: 5
      interval: 5  # Run every 5 epochs
    denoiser:
      vocab_size: 100
      max_nodes: 32
      hidden_dim: 384
```

## Advanced Features

### 1. Custom Edit Types
Add new edit operations:

```python
# In TreeDiffusionMixin.apply_edit()
elif edit.op == "custom_edit":
    # Your custom edit logic
    custom_param = edit.args.get("param", 0)
    # Apply custom transformation
```

### 2. Continuous Leaf Diffusion
The system is designed to work with continuous diffusion on leaf nodes:

```python
# Placeholder for continuous diffusion
def continuous_leaf_diffusion(model, batch, steps=5):
    """Run continuous diffusion on leaf node latents"""
    # This would involve small DDPM models on selected leaves
    pass
```

### 3. Execution-Guided Features
The denoiser uses execution features to guide edit selection:

- **Residual features**: Forecast error patterns
- **FFT features**: Frequency domain characteristics
- **AST tokens**: Tree structure encoding

## Performance Considerations

1. **Fast Evaluation**: `cheap_score()` uses small validation batches
2. **Local Edits**: Edits are applied to specific nodes, not entire tree
3. **Parallel Processing**: Multiple candidates can be evaluated simultaneously
4. **Memory Efficient**: Tree serialization is lightweight

## Troubleshooting

### Common Issues

1. **AttributeError**: Make sure your model inherits from `TreeDiffusionMixin`
2. **Dimension Mismatch**: FFT features are automatically padded to 64 bins
3. **Edit Failures**: Check that edit parameters are within valid ranges

### Debug Mode
```python
# Enable debug output
import logging
logging.basicConfig(level=logging.DEBUG)

# Test individual components
model.serialize()  # Check tree structure
model.apply_edit(edit)  # Test edit application
```

## Research Applications

This discrete diffusion system enables:

1. **Structure Search**: Find optimal tree configurations
2. **Adaptive Models**: Dynamically adjust structure during inference
3. **Multi-Objective Optimization**: Balance accuracy vs. complexity
4. **Interpretable Edits**: Understand which structural changes improve performance

## Future Extensions

1. **Hierarchical Edits**: Edit entire subtrees at once
2. **Conditional Diffusion**: Condition edits on data characteristics
3. **Meta-Learning**: Learn edit strategies across datasets
4. **Continuous Integration**: Seamless integration with continuous diffusion

## References

This implementation is inspired by discrete syntax-tree diffusion approaches in program synthesis and structured prediction, adapted for time series forecasting with D-PAD tree models.
