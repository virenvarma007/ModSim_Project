"""
Command-line interface for the ABM market simulator.
"""

import typer
from typing import Optional
import logging
from pathlib import Path
import yaml

from .config import SimulationConfig
from .simulator import run_simulation
from .validation import validate_simulation
from .plots import plot_simulation_results

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = typer.Typer(help="ABM Market Simulator CLI")


@app.command()
def simulate(
    config: str = typer.Option("configs/baseline.yaml", help="Configuration file path"),
    out: str = typer.Option("out/run1", help="Output directory path"),
    steps: Optional[int] = typer.Option(None, help="Number of simulation steps (overrides config)"),
    agents: Optional[int] = typer.Option(None, help="Number of agents (overrides config)")
):
    """
    Run a market simulation.
    """
    try:
        # Load configuration
        config_path = Path(config)
        if not config_path.exists():
            typer.echo(f"Configuration file not found: {config}")
            raise typer.Exit(1)
        
        sim_config = SimulationConfig.from_yaml(str(config_path))
        
        # Override parameters if provided
        if steps is not None:
            sim_config.steps = steps
        if agents is not None:
            sim_config.n_agents = agents
        
        typer.echo(f"Running simulation with {sim_config.n_agents} agents for {sim_config.steps} steps")
        
        # Create output directory
        output_dir = Path(out)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Run simulation
        results = run_simulation(str(config_path), str(output_dir / "sim.csv"))
        
        typer.echo(f"Simulation completed. Results saved to {output_dir}")
        typer.echo(f"Generated {len(results)} data points")
        
    except Exception as e:
        typer.echo(f"Error running simulation: {e}")
        raise typer.Exit(1)


@app.command()
def validate(
    sim: str = typer.Option(..., help="Path to simulation results CSV"),
    real: str = typer.Option("data/daily_ohlcv_crsp.csv", help="Path to real market data CSV"),
    symbol: str = typer.Option("SPY", help="Symbol to validate against"),
    out: str = typer.Option("out/validation", help="Output directory for validation results")
):
    """
    Validate simulation results against real market data.
    """
    try:
        typer.echo(f"Validating simulation against {symbol} data")
        
        # Create output directory
        output_dir = Path(out)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Run validation
        results = validate_simulation(sim, real, str(output_dir / "validation.csv"), symbol)
        
        typer.echo(f"Validation completed. Results saved to {output_dir}")
        typer.echo(f"Validation score: {results.get('validation_score', 0):.3f}")
        
    except Exception as e:
        typer.echo(f"Error running validation: {e}")
        raise typer.Exit(1)


@app.command()
def plot(
    sim: str = typer.Option(..., help="Path to simulation results CSV"),
    out: str = typer.Option("out/plots", help="Output directory for plots")
):
    """
    Generate plots for simulation results.
    """
    try:
        typer.echo(f"Generating plots for simulation results")
        
        # Create output directory
        output_dir = Path(out)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate plots
        plot_simulation_results(sim, str(output_dir))
        
        typer.echo(f"Plots generated and saved to {output_dir}")
        
    except Exception as e:
        typer.echo(f"Error generating plots: {e}")
        raise typer.Exit(1)


@app.command()
def run(
    config: str = typer.Option("configs/baseline.yaml", help="Configuration file path"),
    out: str = typer.Option("out/run1", help="Output directory path"),
    steps: Optional[int] = typer.Option(None, help="Number of simulation steps"),
    agents: Optional[int] = typer.Option(None, help="Number of agents"),
    validate: bool = typer.Option(True, help="Run validation after simulation"),
    plot: bool = typer.Option(True, help="Generate plots after simulation")
):
    """
    Run complete simulation pipeline (simulate + validate + plot).
    """
    try:
        # Run simulation
        simulate(config, out, steps, agents)
        
        # Run validation if requested
        if validate:
            sim_path = Path(out) / "sim.csv"
            if sim_path.exists():
                validate(str(sim_path), "data/daily_ohlcv_crsp.csv", "SPY", str(Path(out) / "validation"))
            else:
                typer.echo("Warning: Simulation results not found for validation")
        
        # Generate plots if requested
        if plot:
            sim_path = Path(out) / "sim.csv"
            if sim_path.exists():
                plot(str(sim_path), str(Path(out) / "plots"))
            else:
                typer.echo("Warning: Simulation results not found for plotting")
        
        typer.echo("Complete pipeline finished successfully")
        
    except Exception as e:
        typer.echo(f"Error running complete pipeline: {e}")
        raise typer.Exit(1)


@app.command()
def config(
    template: str = typer.Option("baseline", help="Configuration template"),
    out: str = typer.Option("configs/custom.yaml", help="Output configuration file")
):
    """
    Generate a configuration file from template.
    """
    try:
        # Create output directory
        output_path = Path(out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Load template
        template_path = Path(f"configs/{template}.yaml")
        if not template_path.exists():
            typer.echo(f"Template not found: {template_path}")
            raise typer.Exit(1)
        
        # Copy template to output
        with open(template_path, 'r') as f:
            config_data = yaml.safe_load(f)
        
        with open(output_path, 'w') as f:
            yaml.dump(config_data, f, default_flow_style=False, indent=2)
        
        typer.echo(f"Configuration file generated: {output_path}")
        
    except Exception as e:
        typer.echo(f"Error generating configuration: {e}")
        raise typer.Exit(1)


@app.command()
def info():
    """
    Display information about the ABM market simulator.
    """
    typer.echo("ABM Market Simulator")
    typer.echo("===================")
    typer.echo("")
    typer.echo("A hybrid agent-based market simulator with:")
    typer.echo("- Discrete event order book with price-time priority")
    typer.echo("- Behavioral agents (chartist, fundamentalist, market maker)")
    typer.echo("- Payoff-based strategy switching")
    typer.echo("- Validation against real market data")
    typer.echo("")
    typer.echo("Available commands:")
    typer.echo("- simulate: Run a market simulation")
    typer.echo("- validate: Validate simulation against real data")
    typer.echo("- plot: Generate plots for simulation results")
    typer.echo("- run: Run complete pipeline (simulate + validate + plot)")
    typer.echo("- config: Generate configuration file")
    typer.echo("- info: Display this information")
    typer.echo("")
    typer.echo("Example usage:")
    typer.echo("  python -m abm_market.cli run --config configs/baseline.yaml --out out/run1")
    typer.echo("  python -m abm_market.cli simulate --steps 10000 --agents 1000")
    typer.echo("  python -m abm_market.cli validate --sim out/run1/sim.csv --symbol SPY")


if __name__ == "__main__":
    app()
