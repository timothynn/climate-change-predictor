import yaml
import os
from typing import Dict, Any

class ConfigLoader:
    def __init__(self, config_dir: str = "config"):
        self.config_dir = config_dir
    
    def load_config(self, config_name: str) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        config_path = os.path.join(self.config_dir, f"{config_name}.yaml")
        
        try:
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
            return config
        except FileNotFoundError:
            raise FileNotFoundError(f"Config file not found: {config_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing YAML config: {e}")
    
    def update_config(self, config: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
        """Update configuration with new values"""
        updated_config = config.copy()
        
        for key, value in updates.items():
            if isinstance(value, dict) and key in updated_config and isinstance(updated_config[key], dict):
                updated_config[key] = self.update_config(updated_config[key], value)
            else:
                updated_config[key] = value
        
        return updated_config

# Global config instance
config_loader = ConfigLoader()
