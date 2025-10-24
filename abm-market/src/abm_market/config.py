"""
Configuration models using Pydantic for type safety and validation.
"""

from typing import Literal
from pydantic import BaseModel, Field


class BookConfig(BaseModel):
    """Order book configuration."""
    tick_size: float = Field(default=0.01, description="Minimum price increment")
    max_depth_levels: int = Field(default=50, description="Maximum price levels to maintain")
    cancel_prob: float = Field(default=0.02, description="Probability of order cancellation per step")


class AgentConfig(BaseModel):
    """Agent behavior configuration."""
    order_size_mean: int = Field(default=100, description="Mean order size")
    order_size_std: int = Field(default=40, description="Order size standard deviation")
    inv_limit: int = Field(default=1000, description="Maximum inventory per agent")
    
    chartist: dict = Field(default_factory=lambda: {
        "fast": 20,
        "slow": 80,
        "aggressiveness": 0.6
    })
    
    fundamentalist: dict = Field(default_factory=lambda: {
        "kappa": 0.4,
        "aggressiveness": 0.5
    })


class SwitchingConfig(BaseModel):
    """Strategy switching configuration."""
    tau: int = Field(default=300, description="Switching evaluation period")
    temperature: float = Field(default=2.5, description="Softmax temperature for switching")
    social_copy_prob: float = Field(default=0.02, description="Social copying probability")


class FundamentalConfig(BaseModel):
    """Fundamental value model configuration."""
    model: Literal["ar1", "random_walk"] = Field(default="ar1", description="Fundamental model type")
    mu: float = Field(default=0.0, description="Drift parameter")
    phi: float = Field(default=0.98, description="AR(1) coefficient")
    sigma: float = Field(default=0.005, description="Noise scale")


class MicrostructureConfig(BaseModel):
    """Market microstructure configuration."""
    base_spread: float = Field(default=0.02, description="Base bid-ask spread")
    mm_enabled: bool = Field(default=True, description="Enable market maker")


class OutputConfig(BaseModel):
    """Output configuration."""
    save_every: int = Field(default=100, description="Save data every N steps")


class SimulationConfig(BaseModel):
    """Main simulation configuration."""
    seed: int = Field(default=42, description="Random seed")
    n_agents: int = Field(default=500, description="Number of agents")
    steps: int = Field(default=50000, description="Simulation steps")
    dt_seconds: int = Field(default=1, description="Time step in seconds")
    
    book: BookConfig = Field(default_factory=BookConfig)
    agents: AgentConfig = Field(default_factory=AgentConfig)
    switching: SwitchingConfig = Field(default_factory=SwitchingConfig)
    fundamental: FundamentalConfig = Field(default_factory=FundamentalConfig)
    microstructure: MicrostructureConfig = Field(default_factory=MicrostructureConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    
    @classmethod
    def from_yaml(cls, path: str) -> "SimulationConfig":
        """Load configuration from YAML file."""
        import yaml
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        return cls(**data)
