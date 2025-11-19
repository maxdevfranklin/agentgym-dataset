#!/usr/bin/env python3
"""
Convert BabyAI dataset from the current format to the chat-style format
like my_dataset.json.

The chat format includes:
- episode_id
- level
- timestamp
- messages (conversation format with system/user/assistant)
- goal
- total_reward
- done
- steps
"""

import json
import base64
import numpy as np
import blosc
from datetime import datetime
import argparse
from gym_minigrid.minigrid import OBJECT_TO_IDX, COLOR_TO_IDX, STATE_TO_IDX

# Object type mappings (from gym_minigrid)
OBJ_TYPES = {
    0: 'empty',
    1: 'wall',
    2: 'floor',
    3: 'door',
    4: 'key',
    5: 'ball',
    6: 'box',
    7: 'goal',
    8: 'lava',
}

COLOR_NAMES = {
    0: 'red',
    1: 'green',
    2: 'blue',
    3: 'purple',
    4: 'yellow',
    5: 'grey',
}

ACTION_NAMES = {
    0: 'turn left',
    1: 'turn right',
    2: 'move forward',
    3: 'pickup',
    4: 'drop',
    5: 'toggle',
    6: 'done',
}


def decode_images(demo):
    """Decode the base64-encoded blosc-compressed images."""
    images_b64 = demo['images']
    compressed = base64.b64decode(images_b64)
    images = blosc.unpack_array(compressed)
    return images


def describe_observation(image, direction):
    """Convert a 7x7x3 image observation to a text description."""
    # Find visible objects in the observation
    objects = []
    
    # The center of the 7x7 grid (3,3) is where the agent is looking
    # We'll scan the visible area
    for i in range(7):
        for j in range(7):
            obj_type = int(image[i, j, 0])
            color = int(image[i, j, 1])
            state = int(image[i, j, 2])
            
            # Skip empty cells
            if obj_type == 0:
                continue
            
            # Get object name
            obj_name = OBJ_TYPES.get(obj_type, 'unknown')
            color_name = COLOR_NAMES.get(color, '')
            
            # Calculate relative position (simplified - approximate distance and direction)
            # Center is at (3,3), so we calculate relative to that
            rel_i = i - 3
            rel_j = j - 3
            
            # Convert to relative direction based on agent's facing direction
            # This is simplified - a full implementation would need proper coordinate transforms
            distance = int(np.sqrt(rel_i**2 + rel_j**2))
            
            # Determine direction (simplified)
            if rel_j > 0:
                direction_desc = "right"
            elif rel_j < 0:
                direction_desc = "left"
            elif rel_i < 0:
                direction_desc = "right in front of you"
            else:
                direction_desc = "behind you"
            
            # Build description
            if obj_name == 'wall':
                desc = f"There is a wall {direction_desc} {distance} steps away"
            elif obj_name == 'door':
                door_state = "open" if state == 1 else "closed"
                desc = f"There is a {color_name} door {direction_desc} {distance} steps away"
            elif obj_name in ['key', 'ball', 'box']:
                desc = f"There is a {color_name} {obj_name} {direction_desc} {distance} steps away"
            elif obj_name == 'goal':
                desc = f"There is a goal {direction_desc} {distance} steps away"
            else:
                desc = f"There is a {obj_name} {direction_desc} {distance} steps away"
            
            if desc not in objects:
                objects.append(desc)
    
    # Build the full description
    if not objects:
        description = "The room has walls around you."
    else:
        description = "In front of you in this room, you can see several objects: " + ". ".join(objects) + ". The room has walls around you."
    
    return description


def get_available_actions(action_idx, mission_text, objects_in_view):
    """Generate list of available actions based on current state."""
    base_actions = ["turn left", "turn right", "move forward"]
    
    # Add mission-specific actions
    available = base_actions.copy()
    
    # Check if we can see objects that match the mission
    mission_lower = mission_text.lower()
    
    # Look for objects in the mission
    if "ball" in mission_lower:
        if "red" in mission_lower:
            available.append("go to red ball 1")
        elif "blue" in mission_lower:
            available.append("go to blue ball 1")
        elif "green" in mission_lower:
            available.append("go to green ball 1")
        elif "yellow" in mission_lower:
            available.append("go to yellow ball 1")
    
    if "key" in mission_lower:
        if "pick up" in mission_lower or "pickup" in mission_lower:
            if "blue" in mission_lower:
                available.append("pickup blue key 1")
            elif "red" in mission_lower:
                available.append("pickup red key 1")
            elif "green" in mission_lower:
                available.append("pickup green key 1")
            elif "yellow" in mission_lower:
                available.append("pickup yellow key 1")
    
    if "door" in mission_lower:
        if "open" in mission_lower or "unlock" in mission_lower:
            if "red" in mission_lower:
                available.append("go through red door 1")
            elif "blue" in mission_lower:
                available.append("go through blue door 1")
            elif "green" in mission_lower:
                available.append("go through green door 1")
    
    if "goal" in mission_lower:
        available.append("go to goal")
    
    return available


def action_to_text(action_idx, mission_text):
    """Convert action index to text description."""
    if action_idx < len(ACTION_NAMES):
        base_action = ACTION_NAMES[action_idx]
        
        # For pickup/drop/toggle, try to make it more specific based on mission
        if action_idx == 3:  # pickup
            if "key" in mission_text.lower():
                if "blue" in mission_text.lower():
                    return "pickup blue key 1"
                elif "red" in mission_text.lower():
                    return "pickup red key 1"
            return "pickup"
        elif action_idx == 5:  # toggle
            if "door" in mission_text.lower():
                if "red" in mission_text.lower():
                    return "go through red door 1"
                elif "blue" in mission_text.lower():
                    return "go through blue door 1"
            return "toggle"
        else:
            # For navigation actions, try to infer goal-directed actions
            mission_lower = mission_text.lower()
            if "ball" in mission_lower and action_idx == 2:  # move forward toward ball
                if "red" in mission_lower:
                    return "go to red ball 1"
                elif "blue" in mission_lower:
                    return "go to blue ball 1"
                elif "green" in mission_lower:
                    return "go to green ball 1"
                elif "yellow" in mission_lower:
                    return "go to yellow ball 1"
            elif "goal" in mission_lower and action_idx == 2:
                return "go to goal"
            
            return base_action
    
    return f"action {action_idx}"


def convert_demo_to_chat_format(demo, episode_id, level=0):
    """Convert a single demo from BabyAI format to chat format."""
    images = decode_images(demo)
    mission = demo['mission']
    directions = demo['directions']
    actions = demo['actions']
    
    # Get reward and done status from demo (if available)
    # Otherwise default to 1.0 for successful demos
    total_reward = demo.get('reward', 1.0)
    done = demo.get('done', True)  # We only save successful demos
    
    messages = []
    
    # System message
    messages.append({
        "role": "system",
        "content": f"You are an AI agent in a grid-world environment. Your goal is: {mission}"
    })
    
    # Generate conversation for each step
    for step in range(len(actions)):
        # User message: describe current observation
        image = images[step]
        direction = directions[step]
        observation_desc = describe_observation(image, direction)
        
        # Get available actions
        available_actions = get_available_actions(actions[step], mission, observation_desc)
        
        # Check if this is the last step and task is completed
        if step == len(actions) - 1 and done:
            user_content = f"Your goal: {mission}\nYou have reached the {'ball' if 'ball' in mission.lower() else 'key' if 'key' in mission.lower() else 'door' if 'door' in mission.lower() else 'goal'}. The task is completed.\nAvailable actions: {json.dumps(available_actions)}"
        else:
            user_content = f"Your goal: {mission}\n{observation_desc}\nYou are not carrying anything.\nAvailable actions: {json.dumps(available_actions)}"
        
        messages.append({
            "role": "user",
            "content": user_content
        })
        
        # Assistant message: action taken
        action_text = action_to_text(actions[step], mission)
        messages.append({
            "role": "assistant",
            "content": f"I will take the action: {action_text}"
        })
    
    # Final user message if task completed
    # The last user message already indicates completion, so we're done
    
    return {
        "episode_id": episode_id,
        "level": level,
        "timestamp": datetime.now().isoformat(),
        "messages": messages,
        "goal": mission,
        "total_reward": total_reward,
        "done": done,
        "steps": len(actions)
    }


def convert_dataset(input_json, output_json, start_episode_id=0):
    """Convert entire dataset from BabyAI format to chat format."""
    print(f"Loading dataset from {input_json}...")
    with open(input_json, 'r', encoding='utf-8') as f:
        demos = json.load(f)
    
    print(f"Converting {len(demos)} demos to chat format...")
    chat_demos = []
    
    for i, demo in enumerate(demos):
        chat_demo = convert_demo_to_chat_format(demo, start_episode_id + i, level=i % 50)
        chat_demos.append(chat_demo)
        
        if (i + 1) % 10 == 0:
            print(f"Converted {i + 1}/{len(demos)} demos...")
    
    print(f"Saving to {output_json}...")
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(chat_demos, f, indent=2, ensure_ascii=False)
    
    print(f"Done! Converted {len(chat_demos)} demos.")
    return chat_demos


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert BabyAI dataset to chat format")
    parser.add_argument("--input", type=str, default="demos/BabyAI-GoToRedBallGrey-v0_agent.json",
                       help="Input JSON file (BabyAI format)")
    parser.add_argument("--output", type=str, default="demos/BabyAI-GoToRedBallGrey-v0_agent_chat.json",
                       help="Output JSON file (chat format)")
    parser.add_argument("--start-id", type=int, default=0,
                       help="Starting episode ID")
    
    args = parser.parse_args()
    
    convert_dataset(args.input, args.output, args.start_id)

