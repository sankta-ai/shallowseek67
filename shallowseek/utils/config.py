"""
Configuration Management
=========================

Utilities for loading, saving, merging, and validating configurations.

Supports:
- YAML and JSON formats
- Nested configuration structures
- Configuration merging and inheritance
- Schema validation
- Environment variable substitution
- Default value handling

Features:
- Type checking and validation
- Dotted path access (config.model.d_model)
- Dictionary-like interface
- Immutable configurations (optional)
- Configuration templates and presets
"""

import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, field, asdict
import os
import re
from copy import deepcopy


# ============================================================================
# Configuration Class
# ============================================================================

class Config:
    """
    Flexible configuration container with dotted access.

    Features:
    - Dot notation: config.model.d_model
    - Dictionary access: config['model']['d_model']
    - Nested merging
    - Validation
    - Serialization to YAML/JSON

    Examples:
        >>> config = Config({'model': {'d_model': 512}})
        >>> print(config.model.d_model)  # 512
        >>> config.model.d_model = 1024
        >>> config.to_yaml('config.yaml')
    """

    def __init__(self, data: Optional[Dict] = None, immutable: bool = False):
        """
        Args:
            data: Configuration dictionary
            immutable: Make configuration read-only
        """
        self._data = data or {}
        self._immutable = immutable

        # Convert nested dicts to Config objects
        for key, value in self._data.items():
            if isinstance(value, dict):
                self._data[key] = Config(value, immutable=immutable)

    def __getattr__(self, name: str) -> Any:
        """Access config values as attributes."""
        if name.startswith('_'):
            return object.__getattribute__(self, name)

        if name in self._data:
            return self._data[name]

        raise AttributeError(f"Config has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        """Set config values as attributes."""
        if name.startswith('_'):
            object.__setattr__(self, name, value)
            return

        if self._immutable:
            raise ValueError("Cannot modify immutable configuration")

        # Convert dict to Config
        if isinstance(value, dict):
            value = Config(value, immutable=self._immutable)

        self._data[name] = value

    def __getitem__(self, key: str) -> Any:
        """Dictionary-style access."""
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        """Dictionary-style setting."""
        if self._immutable:
            raise ValueError("Cannot modify immutable configuration")

        if isinstance(value, dict):
            value = Config(value, immutable=self._immutable)

        self._data[key] = value

    def __contains__(self, key: str) -> bool:
        """Check if key exists."""
        return key in self._data

    def get(self, key: str, default: Any = None) -> Any:
        """Get value with default."""
        return self._data.get(key, default)

    def keys(self):
        """Get all keys."""
        return self._data.keys()

    def values(self):
        """Get all values."""
        return self._data.values()

    def items(self):
        """Get all items."""
        return self._data.items()

    def to_dict(self) -> Dict:
        """Convert to nested dictionary."""
        result = {}
        for key, value in self._data.items():
            if isinstance(value, Config):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result

    def update(self, other: Union[Dict, 'Config']) -> None:
        """Update configuration with another."""
        if self._immutable:
            raise ValueError("Cannot modify immutable configuration")

        if isinstance(other, Config):
            other = other.to_dict()

        for key, value in other.items():
            if key in self._data and isinstance(self._data[key], Config) and isinstance(value, dict):
                # Recursive merge for nested configs
                self._data[key].update(value)
            else:
                self[key] = value

    def __repr__(self) -> str:
        return f"Config({self._data})"

    def __str__(self) -> str:
        return yaml.dump(self.to_dict(), default_flow_style=False)


# ============================================================================
# Load/Save Functions
# ============================================================================

def load_config(path: str, format: Optional[str] = None) -> Config:
    """
    Load configuration from file.

    Args:
        path: Path to config file
        format: File format ('yaml', 'json', or auto-detect)

    Returns:
        Config object

    Examples:
        >>> config = load_config('config.yaml')
        >>> config = load_config('config.json', format='json')
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    # Auto-detect format
    if format is None:
        format = path.suffix.lstrip('.')

    # Load file
    with open(path, 'r') as f:
        if format in ['yaml', 'yml']:
            data = yaml.safe_load(f)
        elif format == 'json':
            data = json.load(f)
        else:
            raise ValueError(f"Unsupported format: {format}")

    # Substitute environment variables
    data = _substitute_env_vars(data)

    return Config(data)


def save_config(config: Union[Config, Dict], path: str, format: Optional[str] = None) -> None:
    """
    Save configuration to file.

    Args:
        config: Configuration to save
        path: Output path
        format: File format ('yaml' or 'json', auto-detect from extension)

    Examples:
        >>> save_config(config, 'config.yaml')
        >>> save_config(config, 'config.json', format='json')
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Convert to dict
    if isinstance(config, Config):
        data = config.to_dict()
    else:
        data = config

    # Auto-detect format
    if format is None:
        format = path.suffix.lstrip('.')

    # Save file
    with open(path, 'w') as f:
        if format in ['yaml', 'yml']:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
        elif format == 'json':
            json.dump(data, f, indent=2)
        else:
            raise ValueError(f"Unsupported format: {format}")


def merge_configs(*configs: Union[Config, Dict]) -> Config:
    """
    Merge multiple configurations (later configs override earlier ones).

    Args:
        *configs: Configurations to merge

    Returns:
        Merged configuration

    Examples:
        >>> base = load_config('base.yaml')
        >>> override = load_config('override.yaml')
        >>> merged = merge_configs(base, override)
    """
    if not configs:
        return Config()

    # Start with first config
    result = Config(configs[0].to_dict() if isinstance(configs[0], Config) else configs[0])

    # Merge rest
    for config in configs[1:]:
        result.update(config)

    return result


# ============================================================================
# Validation
# ============================================================================

def validate_config(config: Config, schema: Dict) -> List[str]:
    """
    Validate configuration against schema.

    Args:
        config: Configuration to validate
        schema: Validation schema

    Returns:
        List of error messages (empty if valid)

    Schema format:
        {
            'field_name': {
                'type': str/int/float/bool/list/dict,
                'required': bool,
                'default': Any,
                'min': numeric (for numbers),
                'max': numeric (for numbers),
                'choices': list (for enums),
                'schema': dict (for nested configs),
            }
        }

    Examples:
        >>> schema = {
        ...     'd_model': {'type': int, 'required': True, 'min': 128},
        ...     'dropout': {'type': float, 'min': 0.0, 'max': 1.0},
        ... }
        >>> errors = validate_config(config, schema)
        >>> if errors:
        ...     print("Validation errors:", errors)
    """
    errors = []
    config_dict = config.to_dict() if isinstance(config, Config) else config

    # Check all schema fields
    for field, rules in schema.items():
        # Check required
        if rules.get('required', False) and field not in config_dict:
            errors.append(f"Missing required field: {field}")
            continue

        # Skip if not present and not required
        if field not in config_dict:
            continue

        value = config_dict[field]

        # Check type
        expected_type = rules.get('type')
        if expected_type and not isinstance(value, expected_type):
            errors.append(
                f"Field '{field}': expected {expected_type.__name__}, "
                f"got {type(value).__name__}"
            )
            continue

        # Check numeric bounds
        if isinstance(value, (int, float)):
            if 'min' in rules and value < rules['min']:
                errors.append(f"Field '{field}': value {value} < minimum {rules['min']}")
            if 'max' in rules and value > rules['max']:
                errors.append(f"Field '{field}': value {value} > maximum {rules['max']}")

        # Check choices
        if 'choices' in rules and value not in rules['choices']:
            errors.append(
                f"Field '{field}': value '{value}' not in choices {rules['choices']}"
            )

        # Recursive validation for nested configs
        if 'schema' in rules and isinstance(value, dict):
            nested_errors = validate_config(value, rules['schema'])
            errors.extend([f"{field}.{e}" for e in nested_errors])

    return errors


# ============================================================================
# Environment Variable Substitution
# ============================================================================

def _substitute_env_vars(data: Any) -> Any:
    """
    Recursively substitute environment variables in config.

    Supports syntax: ${VAR_NAME} or ${VAR_NAME:default_value}

    Examples:
        ${HOME}           -> /home/user
        ${MISSING:value}  -> value
    """
    if isinstance(data, dict):
        return {k: _substitute_env_vars(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [_substitute_env_vars(item) for item in data]
    elif isinstance(data, str):
        # Pattern: ${VAR_NAME} or ${VAR_NAME:default}
        pattern = r'\$\{([^}:]+)(?::([^}]*))?\}'

        def replace(match):
            var_name = match.group(1)
            default = match.group(2) if match.group(2) is not None else ''
            return os.environ.get(var_name, default)

        return re.sub(pattern, replace, data)
    else:
        return data


# ============================================================================
# Configuration Templates
# ============================================================================

class ConfigTemplate:
    """
    Pre-defined configuration templates.

    Provides common configurations for different scenarios.
    """

    @staticmethod
    def training_config(
        model_size: str = 'small',
        task: str = 'pretrain',
    ) -> Config:
        """
        Create training configuration template.

        Args:
            model_size: 'small' (670M), 'medium' (1.5B), 'large' (3B)
            task: 'pretrain', 'finetune', 'agentic'

        Returns:
            Configuration object
        """
        # Base config
        config_dict = {
            'model': {
                'd_model': 512 if model_size == 'small' else 1024,
                'n_streams': 4,
                'n_layers': 12,
            },
            'training': {
                'batch_size': 32 if task == 'pretrain' else 8,
                'learning_rate': 3e-4,
                'max_steps': 100000,
                'warmup_steps': 1000,
                'weight_decay': 0.1,
            },
            'data': {
                'max_length': 2048,
                'dataset_path': '${DATA_DIR}/train.jsonl',
            },
            'logging': {
                'log_interval': 100,
                'eval_interval': 1000,
                'save_interval': 5000,
            },
        }

        # Task-specific adjustments
        if task == 'finetune':
            config_dict['training']['learning_rate'] = 1e-5
            config_dict['training']['max_steps'] = 10000
        elif task == 'agentic':
            config_dict['model']['enable_agentic_layer'] = True
            config_dict['training']['learning_rate'] = 5e-5

        return Config(config_dict)

    @staticmethod
    def inference_config(
        mode: str = 'balanced',
    ) -> Config:
        """
        Create inference configuration template.

        Args:
            mode: 'fast' (mobile), 'balanced', 'quality' (server)

        Returns:
            Configuration object
        """
        configs = {
            'fast': {
                'model': {
                    'mobile_optimized': True,
                    'use_quantization': True,
                    'precision': 'int4',
                },
                'inference': {
                    'max_new_tokens': 512,
                    'temperature': 0.8,
                    'top_p': 0.9,
                    'use_cache': True,
                },
            },
            'balanced': {
                'model': {
                    'mobile_optimized': False,
                    'use_quantization': False,
                    'precision': 'fp16',
                },
                'inference': {
                    'max_new_tokens': 1024,
                    'temperature': 0.7,
                    'top_p': 0.9,
                    'use_cache': True,
                },
            },
            'quality': {
                'model': {
                    'mobile_optimized': False,
                    'use_quantization': False,
                    'precision': 'fp32',
                },
                'inference': {
                    'max_new_tokens': 2048,
                    'temperature': 0.7,
                    'top_p': 0.95,
                    'use_cache': True,
                    'use_self_consistency': True,
                    'n_samples': 5,
                },
            },
        }

        return Config(configs.get(mode, configs['balanced']))


# ============================================================================
# Utility Functions
# ============================================================================

def get_config_diff(config1: Config, config2: Config) -> Dict:
    """
    Get differences between two configurations.

    Args:
        config1: First configuration
        config2: Second configuration

    Returns:
        Dictionary of differences

    Example:
        >>> diff = get_config_diff(old_config, new_config)
        >>> print(diff)
        {'model.d_model': (512, 1024), 'training.lr': (3e-4, 1e-5)}
    """
    def _diff_recursive(d1: Dict, d2: Dict, prefix: str = '') -> Dict:
        differences = {}

        # Check all keys in both dicts
        all_keys = set(d1.keys()) | set(d2.keys())

        for key in all_keys:
            path = f"{prefix}.{key}" if prefix else key

            if key not in d1:
                differences[path] = (None, d2[key])
            elif key not in d2:
                differences[path] = (d1[key], None)
            elif isinstance(d1[key], dict) and isinstance(d2[key], dict):
                # Recursive comparison
                nested_diff = _diff_recursive(d1[key], d2[key], path)
                differences.update(nested_diff)
            elif d1[key] != d2[key]:
                differences[path] = (d1[key], d2[key])

        return differences

    return _diff_recursive(config1.to_dict(), config2.to_dict())


def flatten_config(config: Config, sep: str = '.') -> Dict[str, Any]:
    """
    Flatten nested configuration to flat dictionary.

    Args:
        config: Configuration to flatten
        sep: Separator for nested keys

    Returns:
        Flattened dictionary

    Example:
        >>> config = Config({'model': {'d_model': 512}})
        >>> flat = flatten_config(config)
        >>> print(flat)
        {'model.d_model': 512}
    """
    def _flatten_recursive(data: Dict, prefix: str = '') -> Dict:
        result = {}

        for key, value in data.items():
            path = f"{prefix}{sep}{key}" if prefix else key

            if isinstance(value, dict):
                result.update(_flatten_recursive(value, path))
            else:
                result[path] = value

        return result

    return _flatten_recursive(config.to_dict())


def unflatten_config(flat_dict: Dict[str, Any], sep: str = '.') -> Config:
    """
    Unflatten dictionary to nested configuration.

    Args:
        flat_dict: Flattened dictionary
        sep: Separator for nested keys

    Returns:
        Nested configuration

    Example:
        >>> flat = {'model.d_model': 512}
        >>> config = unflatten_config(flat)
        >>> print(config.model.d_model)
        512
    """
    result = {}

    for key, value in flat_dict.items():
        parts = key.split(sep)
        current = result

        for part in parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]

        current[parts[-1]] = value

    return Config(result)


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: Configuration management
    """
    print("Example: Configuration Management")
    print("=" * 60)

    # 1. Create configuration
    print("\n1. Creating configuration...")
    config = Config({
        'model': {
            'd_model': 512,
            'n_layers': 12,
            'dropout': 0.1,
        },
        'training': {
            'batch_size': 32,
            'learning_rate': 3e-4,
        },
    })

    print(f"   d_model: {config.model.d_model}")
    print(f"   batch_size: {config.training.batch_size}")

    # 2. Modify configuration
    print("\n2. Modifying configuration...")
    config.model.d_model = 1024
    print(f"   New d_model: {config.model.d_model}")

    # 3. Save configuration
    print("\n3. Saving configuration...")
    save_config(config, '/tmp/test_config.yaml')
    print("   Saved to /tmp/test_config.yaml")

    # 4. Load configuration
    print("\n4. Loading configuration...")
    loaded = load_config('/tmp/test_config.yaml')
    print(f"   Loaded d_model: {loaded.model.d_model}")

    # 5. Merge configurations
    print("\n5. Merging configurations...")
    override = Config({'model': {'d_model': 2048}, 'new_field': 'value'})
    merged = merge_configs(config, override)
    print(f"   Merged d_model: {merged.model.d_model}")
    print(f"   New field: {merged.new_field}")

    # 6. Validation
    print("\n6. Validating configuration...")
    schema = {
        'd_model': {'type': int, 'required': True, 'min': 128},
        'n_layers': {'type': int, 'min': 1, 'max': 100},
        'dropout': {'type': float, 'min': 0.0, 'max': 1.0},
    }
    errors = validate_config(config.model, schema)
    print(f"   Validation errors: {errors if errors else 'None'}")

    # 7. Configuration template
    print("\n7. Using configuration template...")
    template = ConfigTemplate.training_config(model_size='small', task='pretrain')
    print(f"   Template d_model: {template.model.d_model}")
    print(f"   Template batch_size: {template.training.batch_size}")

    print("\n✓ Example complete!")
