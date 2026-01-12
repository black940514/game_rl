# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PPO (Proximal Policy Optimization) based reinforcement learning system for SWF games running in Elmedia Player. The system captures game screens, processes them as states, and sends keyboard inputs as actions to learn optimal game-playing strategies.

## Commands

### Development Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Testing
```bash
# Test environment (screen capture, keyboard control)
python test_environment.py

# Run specific test
# - Option 0: Window detection test
# - Option 1: Screen capture test
# - Option 2: Keyboard event test
# - Option 3: Full integration test
```

### Training
```bash
# Train PPO agent
python train.py

# Training will:
# - Launch the SWF game in Elmedia Player
# - Capture screens and send keyboard inputs
# - Save checkpoints to checkpoints/ directory
# - Generate training curves in checkpoints/training_curves.png
```

### Evaluation
```bash
# Evaluate trained model
python evaluate.py

# Requires:
# - Path to checkpoint file (.pth)
# - Path to SWF game file
# - Number of evaluation episodes
```

### Configuration
```bash
# View current configuration
python config.py
```

## Architecture

### Core Components

**models.py** - Actor-Critic neural network
- `ActorCritic`: Single network with two heads (policy + value)
- Supports both image input (CNN) and vector input (FC layers)
- Image input: (H, W, C) → CNN → Features → Shared layers → Actor/Critic heads
- Vector input: (N,) → FC → Shared layers → Actor/Critic heads

**ppo.py** - PPO algorithm implementation
- `PPOMemory`: Stores transitions (state, action, log_prob, value, reward, done)
- `PPO`: Main algorithm class
  - `select_action()`: Choose action given state (with/without exploration)
  - `compute_gae()`: Calculate Generalized Advantage Estimation
  - `update()`: Perform PPO update with clipped surrogate objective
  - Memory cleared after each update

**environment.py** - Game environment wrapper
- `SWFGameEnv`: Gym-like interface for SWF games
  - `launch_game()`: Opens game in Elmedia Player via macOS `open` command
  - `find_window()`: Locates game window using AppleScript
  - `capture_screen()`: Takes screenshot using mss, preprocesses (grayscale, resize, normalize)
  - `send_key()`: Sends keyboard input via pyautogui
  - `step()`: Execute action, return (observation, reward, done, info)
  - `reset()`: Reset game state
  - `_calculate_reward()`: Custom reward function (must be implemented per game)
  - `_check_done()`: Custom termination condition (must be implemented per game)

**train.py** - Training loop
- `Trainer`: Manages training process
  - Collects experiences until `update_interval`
  - Calls `ppo.update()` to perform policy updates
  - Saves checkpoints every `save_interval` episodes
  - Plots training curves (rewards, lengths, losses)

### Data Flow

1. **State Capture**: `environment.capture_screen()` → preprocessed image (84x84x1 or 84x84x3)
2. **Action Selection**: State → `ActorCritic.forward()` → logits, value → sample action from policy
3. **Action Execution**: Action index → key name → `pyautogui.press()` → game receives input
4. **Transition Storage**: (state, action, log_prob, value, reward, done) → `PPOMemory`
5. **Policy Update**: Accumulated transitions → compute GAE → PPO loss → gradient descent

### Key Design Decisions

- **Frame skip**: Actions repeated for `frame_skip` frames to reduce temporal correlation
- **Screen preprocessing**: Grayscale conversion and resizing to reduce input dimensionality
- **GAE**: Used instead of simple TD for better bias-variance tradeoff
- **Clipped objective**: PPO's signature feature for stable policy updates
- **macOS specific**: Uses AppleScript for window management and pyautogui for input

## Game-Specific Customization

When adapting to a new game, modify these functions in `environment.py`:

1. **`_calculate_reward()`**: Define how to extract rewards from game state
   - Use OCR (pytesseract) to read score from screen
   - Use template matching (cv2.matchTemplate) to detect specific patterns
   - Use pixel-based heuristics (e.g., color changes)

2. **`_check_done()`**: Define when episode should terminate
   - Detect "Game Over" screen using template matching
   - Set maximum episode length
   - Detect game completion conditions

3. **`ACTION_SPACE`** in config.py: Define available keyboard inputs
   - Match the game's control scheme
   - Include 'noop' for no-operation action

4. **Reward shaping**: Critical for learning
   - Dense rewards better than sparse
   - Normalize reward scale (avoid very large/small values)
   - Consider potential-based reward shaping

## Configuration Management

All hyperparameters centralized in `config.py`:
- Environment settings (action space, screen size, frame skip)
- PPO hyperparameters (learning rate, gamma, GAE lambda, clip epsilon)
- Training settings (episodes, steps, update interval)
- Logging settings (save/log intervals, checkpoint directory)

Modify `config.py` rather than hardcoding values in scripts.

## Common Issues

**Screen capture permission denied**:
- macOS: System Preferences → Security & Privacy → Privacy → Screen Recording → Enable Terminal/IDE

**Keyboard input not working**:
- macOS: System Preferences → Security & Privacy → Privacy → Accessibility → Enable Terminal/IDE

**Cannot find game window**:
- Set `WINDOW_NAME` in config.py to exact window title
- Or manually set `SCREEN_REGION` as (x, y, width, height)

**CUDA out of memory**:
- Reduce `BATCH_SIZE` in config.py
- Reduce `UPDATE_INTERVAL`
- Reduce `RESIZE_SHAPE` (e.g., from (84,84) to (64,64))

## Dependencies

Core:
- PyTorch: Deep learning framework
- mss: Fast screen capture
- pyautogui: Keyboard/mouse automation
- Pillow: Image processing

Development:
- matplotlib: Plotting training curves
- numpy: Numerical operations

Optional (for advanced features):
- opencv-python: Computer vision (template matching, OCR preprocessing)
- pytesseract: OCR for reading in-game text

## File Dependencies

When modifying files, be aware of these dependencies:
- `train.py` → imports `environment.py`, `ppo.py`, `config.py`
- `ppo.py` → imports `models.py`
- `test_environment.py` → imports `environment.py`
- `evaluate.py` → imports `environment.py`, `ppo.py`
- All scripts can read from `config.py` for settings
