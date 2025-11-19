#!/usr/bin/env python3
"""
Script to explain the BabyAI dataset format and visualize image observations.
"""

import json
import base64
import numpy as np
import blosc

def load_json_demo(json_path, demo_idx=0):
    """Load a demo from JSON file."""
    with open(json_path, 'r', encoding='utf-8') as f:
        demos = json.load(f)
    return demos[demo_idx]

def decode_images(demo):
    """Decode the base64-encoded blosc-compressed images."""
    images_b64 = demo['images']
    compressed = base64.b64decode(images_b64)
    images = blosc.unpack_array(compressed)
    return images

def explain_image_encoding():
    """Explain what the image observations represent."""
    print("=" * 70)
    print("BabyAI Image Observation Format")
    print("=" * 70)
    print()
    print("The 'images' field contains a 7×7×3 encoded observation grid.")
    print("This is NOT RGB pixels - it's a compact symbolic encoding.")
    print()
    print("Format: [num_steps, 7, 7, 3]")
    print("  - num_steps: Number of time steps in the episode")
    print("  - 7×7: Partial view of the environment (agent's field of view)")
    print("  - 3: Three values per cell encoding:")
    print("      [0] = Object type (wall, door, key, ball, box, etc.)")
    print("      [1] = Color (red, green, blue, yellow, grey, etc.)")
    print("      [2] = State (open/closed for doors, etc.)")
    print()
    print("The agent can only see a 7×7 grid in front of them (partial observability).")
    print("Each cell encodes what object is in that position.")
    print()
    print("For more details, see: https://github.com/maximecb/gym-minigrid")
    print()

def explain_mission_variety():
    """Explain why missions are always the same."""
    print("=" * 70)
    print("Why Only 'go to the red ball' Mission?")
    print("=" * 70)
    print()
    print("The BabyAI-GoToRedBallGrey-v0 environment is designed for a single task:")
    print("  - Always places a red ball in the environment")
    print("  - Always generates the instruction: 'go to the red ball'")
    print("  - Adds grey distractors (other objects) to make it harder")
    print()
    print("This is intentional - it's a simple, focused task for learning.")
    print()
    print("To get variety in missions, use different environments:")
    print("  - BabyAI-GoToObj-v0: Different objects and colors")
    print("  - BabyAI-GoToLocal-v0: Local navigation tasks")
    print("  - BabyAI-PickupLoc-v0: Pickup tasks")
    print("  - BabyAI-PutNextLocal-v0: Placement tasks")
    print()
    print("Each environment generates different types of missions.")
    print()

def show_demo_example(json_path):
    """Show an example from the dataset."""
    print("=" * 70)
    print("Example from Your Dataset")
    print("=" * 70)
    print()
    
    demo = load_json_demo(json_path, 0)
    images = decode_images(demo)
    
    print(f"Mission: {demo['mission']}")
    print(f"Number of steps: {len(demo['actions'])}")
    print(f"Image shape: {images.shape}")
    print(f"  - {images.shape[0]} time steps")
    print(f"  - {images.shape[1]}×{images.shape[2]} grid cells")
    print(f"  - {images.shape[3]} encoding values per cell")
    print()
    print("First observation (first time step):")
    print(f"  Shape: {images[0].shape}")
    print(f"  Sample cell [3,3] values: {images[0, 3, 3, :]}")
    print(f"    - Object type: {images[0, 3, 3, 0]}")
    print(f"    - Color: {images[0, 3, 3, 1]}")
    print(f"    - State: {images[0, 3, 3, 2]}")
    print()
    print("Actions taken:", demo['actions'])
    print("Directions:", demo['directions'])
    print()

if __name__ == "__main__":
    import sys
    
    explain_mission_variety()
    explain_image_encoding()
    
    # Try to show an example if the file exists
    json_path = "demos/BabyAI-GoToRedBallGrey-v0_agent.json"
    try:
        show_demo_example(json_path)
    except FileNotFoundError:
        print(f"Could not find {json_path}")
        print("Run make_dataset.py first to generate the dataset.")
    except Exception as e:
        print(f"Error loading example: {e}")

