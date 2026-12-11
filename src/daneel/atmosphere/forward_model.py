import matplotlib.pyplot as plt
import numpy as np
import taurex.log

from taurex.cache import OpacityCache, CIACache
from taurex.temperature import Guillot2010
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.model import TransmissionModel
from taurex.contributions import (
    AbsorptionContribution,
    CIAContribution,
    RayleighContribution,
)
from taurex.binning import SimpleBinner


class ForwardModel:
    """Atmospheric forward model for exoplanet transmission spectroscopy.

    This class generates synthetic transmission spectra using TauREx
    and provides saving and visualization capabilities.
    """

    def __init__(self, params_dict):
        """Initialize the forward model from a dictionary loaded from YAML."""
        taurex.log.disableLogging()

        # Initialize opacity caches
        OpacityCache().set_opacity_path(params_dict['opacity_path'])
        CIACache().set_cia_path(params_dict['cia_path'])

        # Initialize planetary parameters
        self.planet = Planet(
            planet_radius=params_dict['planet_radius'],
            planet_mass=params_dict['planet_mass'],
        )

        # Initialize stellar parameters
        self.star = BlackbodyStar(
            temperature=params_dict['stellar_temperature'],
            radius=params_dict['stellar_radius'],
        )

        # Initialize atmospheric temperature profile
        self.temperature = Guillot2010(T_irr=params_dict['T_irr'])

        # Initialize atmospheric chemistry
        self.chemistry = TaurexChemistry(
            fill_gases=['H2', 'He'],
            ratio=params_dict['he_h2_ratio'],
        )

        for gas, ratio in params_dict['abundances'].items():
            self.chemistry.addGas(ConstantGas(gas, mix_ratio=ratio))

        # Initialize transmission model
        self.model = TransmissionModel(
            planet=self.planet,
            temperature_profile=self.temperature,
            chemistry=self.chemistry,
            star=self.star,
            atm_min_pressure=params_dict['atm_min_pressure'],
            atm_max_pressure=params_dict['atm_max_pressure'],
            nlayers=params_dict['nlayers'],
        )

        # Add atmospheric opacity contributions
        self.model.add_contribution(AbsorptionContribution())
        self.model.add_contribution(
            CIAContribution(cia_pairs=params_dict['cia_pairs'])
        )
        self.model.add_contribution(RayleighContribution())
        self.model.build()

        # Define the wavelength grid and convert it to wavenumbers
        wavelength_grid = np.logspace(
            params_dict['log_wavelength_min'],
            params_dict['log_wavelength_max'],
            params_dict['n_wavelengths'],
        )
        self.wngrid = np.sort(10000 / wavelength_grid)
        self.binner = SimpleBinner(wngrid=self.wngrid)

        # Output filename from YAML
        self.output_file = params_dict['output_file']

    def compute_spectrum(self):
        """Compute and bin the spectrum; return an (N, 3) NumPy array."""
        # Compute the native transmission spectrum
        self.res = self.model.model()

        # Bin the model on the chosen wavenumber grid
        bin_wn, bin_rprs, _, _ = self.binner.bin_model(self.res)

        # Convert wavenumber to wavelength in micrometres
        wavelength_um = 10000 / bin_wn
        transit_depth = bin_rprs

        # Assign a constant uncertainty of 10 ppm (no added noise)
        uncertainty = np.full_like(transit_depth, 1e-5, dtype=float)

        # Assemble and sort the three-column spectrum by wavelength
        self.spectrum = np.column_stack(
            (wavelength_um, transit_depth, uncertainty)
        )
        self.spectrum = self.spectrum[np.argsort(self.spectrum[:, 0])]

        return self.spectrum

    def save_spectrum(self):
        """Save the transmission spectrum to the filename specified in YAML."""
        if not hasattr(self, 'spectrum'):
            self.compute_spectrum()

        np.savetxt(
            self.output_file,
            self.spectrum,
            fmt='%.10e',
            header='Wavelength_um Transit_depth Uncertainty',
        )
        print(f"Spectrum saved to {self.output_file}")

    def plot_spectrum(self, output_file='spectrum.png', show=False):
        """Plot and save the transmission spectrum (optional)."""
        if not hasattr(self, 'spectrum'):
            self.compute_spectrum()

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(self.spectrum[:, 0], self.spectrum[:, 1])
        ax.set(
            xlabel=r'Wavelength [$\mu$m]',
            ylabel=r'Transit depth $(R_{\mathrm{eff}}/R_\star)^2$',
            xscale='log',
        )
        fig.tight_layout()
        fig.savefig(output_file, dpi=150)
        if show:
            plt.show()
        plt.close(fig)
        print(f"Spectrum plot saved to {output_file}")

    def run(self):
        """Run the complete workflow: compute and save the spectrum."""
        self.compute_spectrum()
        self.save_spectrum()
        #self.plot_spectrum() #uncomment to save the plot of the spectrum