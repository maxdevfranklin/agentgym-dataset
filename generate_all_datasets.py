#!/usr/bin/env python3
"""
Generate datasets for all BabyAI environments.

This script iterates through all available BabyAI environments and generates
datasets with the specified number of episodes for each environment.
"""

import argparse
import logging
import sys
import time
import traceback
from datetime import datetime

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

import babyai
from babyai.levels import level_dict
from make_dataset import generate_demos, logger

logging.basicConfig(level='INFO', format="%(asctime)s: %(levelname)s: %(message)s")


def get_all_environments():
    """Get list of all available BabyAI environments."""
    environments = []
    for level_name in sorted(level_dict.keys()):
        env_name = f'BabyAI-{level_name}-v0'
        environments.append(env_name)
    return environments


def generate_dataset_for_env(env_name, episodes, valid_episodes, seed, 
                             log_interval, save_interval, filter_steps, 
                             chat_format, skip_existing=False):
    """Generate dataset for a single environment."""
    logger.info("=" * 80)
    logger.info(f"Processing: {env_name}")
    logger.info("=" * 80)
    
    start_time = time.time()
    
    try:
        # Generate training dataset
        train_path = generate_demos(
            env_name,
            episodes,
            valid=False,
            seed=seed,
            demos_name=None,
            log_interval=log_interval,
            save_interval=save_interval,
            filter_steps=filter_steps
        )
        
        # Generate validation dataset if requested
        valid_path = None
        if valid_episodes > 0:
            valid_path = generate_demos(
                env_name,
                valid_episodes,
                valid=True,
                seed=int(1e9),  # Different seed for validation
                demos_name=None,
                log_interval=log_interval,
                save_interval=save_interval,
                filter_steps=filter_steps
            )
        
        # Convert to chat format if requested
        if chat_format:
            try:
                from convert_to_chat_format import convert_dataset
                
                # Convert training dataset
                train_chat_path = train_path.replace('.json', '_chat.json')
                logger.info(f"Converting training dataset to chat format...")
                convert_dataset(train_path, train_chat_path, start_episode_id=0)
                
                # Convert validation dataset if it exists
                if valid_episodes > 0:
                    valid_chat_path = valid_path.replace('.json', '_chat.json')
                    logger.info(f"Converting validation dataset to chat format...")
                    convert_dataset(valid_path, valid_chat_path, start_episode_id=episodes)
                
            except Exception as e:
                logger.warning(f"Failed to convert to chat format: {e}")
        
        elapsed = time.time() - start_time
        logger.info(f"✓ Successfully completed {env_name} in {elapsed:.1f} seconds")
        logger.info(f"  Training: {train_path}")
        if valid_path:
            logger.info(f"  Validation: {valid_path}")
        
        return True, elapsed
        
    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"✗ Failed to process {env_name} after {elapsed:.1f} seconds")
        logger.error(f"  Error: {str(e)}")
        if logger.level <= logging.DEBUG:
            traceback.print_exc()
        return False, elapsed


def main():
    parser = argparse.ArgumentParser(
        description='Generate datasets for all BabyAI environments',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1000,
        help="Number of training episodes per environment"
    )
    parser.add_argument(
        "--valid-episodes",
        type=int,
        default=0,
        help="Number of validation episodes per environment (0 to disable)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=100,
        help="Interval between progress reports"
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=10000,
        help="Interval between intermediate saves (0 to disable)"
    )
    parser.add_argument(
        "--filter-steps",
        type=int,
        default=0,
        help="Filter out demos with more than this many steps (0 to disable)"
    )
    parser.add_argument(
        "--chat-format",
        action="store_true",
        help="Also convert datasets to chat format"
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip environments that already have datasets"
    )
    parser.add_argument(
        "--env-filter",
        type=str,
        default=None,
        help="Only process environments matching this filter (e.g., 'GoTo' to only process GoTo* environments)"
    )
    parser.add_argument(
        "--max-envs",
        type=int,
        default=None,
        help="Maximum number of environments to process (for testing)"
    )
    
    args = parser.parse_args()
    
    # Get all environments
    all_envs = get_all_environments()
    
    # Apply filter if specified
    if args.env_filter:
        all_envs = [env for env in all_envs if args.env_filter in env]
        logger.info(f"Filtered to {len(all_envs)} environments matching '{args.env_filter}'")
    
    # Limit number of environments if specified
    if args.max_envs:
        all_envs = all_envs[:args.max_envs]
        logger.info(f"Limited to first {args.max_envs} environments")
    
    total_envs = len(all_envs)
    logger.info("=" * 80)
    logger.info("BabyAI Dataset Generation - All Environments")
    logger.info("=" * 80)
    logger.info(f"Total environments: {total_envs}")
    logger.info(f"Episodes per environment: {args.episodes}")
    logger.info(f"Validation episodes: {args.valid_episodes}")
    logger.info(f"Chat format: {args.chat_format}")
    logger.info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)
    
    # Statistics
    successful = []
    failed = []
    total_time = 0
    
    # Process each environment
    for idx, env_name in enumerate(all_envs, 1):
        logger.info(f"\n[{idx}/{total_envs}] Processing {env_name}...")
        
        success, elapsed = generate_dataset_for_env(
            env_name,
            args.episodes,
            args.valid_episodes,
            args.seed + idx,  # Different seed for each environment
            args.log_interval,
            args.save_interval,
            args.filter_steps,
            args.chat_format,
            args.skip_existing
        )
        
        total_time += elapsed
        
        if success:
            successful.append(env_name)
        else:
            failed.append(env_name)
        
        # Progress summary
        logger.info(f"\nProgress: {idx}/{total_envs} environments processed")
        logger.info(f"  Successful: {len(successful)}")
        logger.info(f"  Failed: {len(failed)}")
        logger.info(f"  Total time: {total_time/60:.1f} minutes")
        if idx < total_envs:
            avg_time = total_time / idx
            remaining = (total_envs - idx) * avg_time
            logger.info(f"  Estimated time remaining: {remaining/60:.1f} minutes")
    
    # Final summary
    logger.info("\n" + "=" * 80)
    logger.info("FINAL SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Total environments: {total_envs}")
    logger.info(f"Successful: {len(successful)}")
    logger.info(f"Failed: {len(failed)}")
    logger.info(f"Total time: {total_time/60:.1f} minutes ({total_time/3600:.2f} hours)")
    logger.info(f"Average time per environment: {total_time/total_envs:.1f} seconds")
    
    if successful:
        logger.info(f"\nSuccessfully processed environments:")
        for env in successful:
            logger.info(f"  ✓ {env}")
    
    if failed:
        logger.info(f"\nFailed environments:")
        for env in failed:
            logger.info(f"  ✗ {env}")
        logger.info("\nYou can retry failed environments individually using:")
        logger.info("  py make_dataset.py --env <ENV_NAME> --episodes <N>")
        return 1
    
    logger.info("\n" + "=" * 80)
    logger.info("All environments processed successfully!")
    logger.info("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
