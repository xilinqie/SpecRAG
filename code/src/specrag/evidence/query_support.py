"""Query-grounded helpers for hierarchical multi-spectral evidence.

NMR supports scaffold retrieval, while IR and MS contribute functional-group,
molecular-mass, isotope, and neutral-loss evidence. These helpers inspect only
the query spectra and therefore do not reveal the query structure.
"""
from __future__ import annotations

IR_DIAGNOSTIC_BANDS = [
    (3200, 3600, "O-H/N-H"), (2200, 2280, "nitrile/alkyne"),
    (1740, 1800, "ester/anhydride C=O"), (1690, 1740, "ketone/aldehyde/acid C=O"),
    (1630, 1690, "amide C=O / C=C"), (1500, 1620, "aromatic ring"),
    (1180, 1310, "C-O (ester/ether/acid)"), (1000, 1170, "C-O (alcohol/ether)"),
]
MS_NEUTRAL_LOSSES = {15: "CH3", 17: "OH/NH3", 18: "H2O (alcohol/acid)", 27: "HCN", 28: "CO/C2H4",
         29: "CHO/C2H5", 30: "CH2O/NO", 31: "OCH3 (methoxy)", 42: "ketene/C3H6",
         43: "acetyl/C3H7", 44: "CO2 (carboxyl)", 45: "COOH/OC2H5", 46: "NO2/HCOOH",
         60: "AcOH", 79: "Br", 80: "HBr"}


def detect_ir_band_cues(peaks):
    detected_bands = []
    for lower_bound, upper_bound, label in IR_DIAGNOSTIC_BANDS:
        if (
            any(lower_bound <= peak <= upper_bound for peak in peaks)
            and label not in detected_bands
        ):
            detected_bands.append(label)
    return detected_bands


def extract_ms_spectral_cues(peaks):
    if not peaks:
        return None, []
    molecular_weight = max(peaks)
    neutral_losses = []
    for peak in peaks:
        mass_difference = int(round(molecular_weight - peak))
        if (
            1 <= mass_difference <= 90
            and mass_difference in MS_NEUTRAL_LOSSES
            and MS_NEUTRAL_LOSSES[mass_difference] not in neutral_losses
        ):
            neutral_losses.append(MS_NEUTRAL_LOSSES[mass_difference])
    return molecular_weight, neutral_losses[:4]


def detect_ms_halogen_cue(mass_to_charge, intensities):
    """Detect Cl/Br from an M/M+2 isotope ratio among prominent ions. Returns 'Cl'/'Br'/None.

    35Cl:37Cl ~ 3:1 (M+2 ~ 0.32*M); 79Br:81Br ~ 1:1 (M+2 ~ 1.0*M). Ratio-based, hence
    independent of intensity normalisation. This is the one spectrally reliable halogen cue
    (NMR/IR barely see halogens), which is exactly why neighbour-transfer flunked haloalkane.
    """
    if (
        not mass_to_charge
        or not intensities
        or len(mass_to_charge) != len(intensities)
    ):
        return None
    intensity_values = list(intensities)
    maximum_intensity = max(intensity_values) if intensity_values else 0.0
    if maximum_intensity <= 0:
        return None
    for mass, intensity in zip(mass_to_charge, intensity_values):
        if intensity < 0.15 * maximum_intensity:
            continue
        for isotope_mass, isotope_intensity in zip(
            mass_to_charge, intensity_values
        ):
            if (
                abs(isotope_mass - (mass + 2.0)) <= 0.5
                and isotope_intensity > 0.03 * maximum_intensity
            ):
                isotope_ratio = isotope_intensity / intensity
                if 0.22 <= isotope_ratio <= 0.42:
                    return "Cl"
                if 0.75 <= isotope_ratio <= 1.30:
                    return "Br"
    return None


def _has_peak_between(values, lower_bound, upper_bound):
    return any(
        lower_bound <= value <= upper_bound for value in (values or [])
    )


def detect_query_spectral_support(spectra):
    """Boolean diagnostic flags read from the QUERY's OWN spectra (leakage-safe)."""
    carbon_shifts = spectra.get("c") or []
    proton_shifts = spectra.get("h") or []
    infrared_peaks = spectra.get("ir") or []
    return {
        "aromatic_support": _has_peak_between(carbon_shifts, 108, 152)
        or _has_peak_between(infrared_peaks, 1450, 1620)
        or _has_peak_between(proton_shifts, 6.3, 8.7),
        "carbonyl_support": _has_peak_between(infrared_peaks, 1630, 1820)
        or _has_peak_between(carbon_shifts, 155, 210),
        "carboxyl_carbon_support": _has_peak_between(carbon_shifts, 166, 185),
        "heteroatom_hydrogen_stretch": _has_peak_between(
            infrared_peaks, 3120, 3680
        ),
        "carbon_heteroatom_single_bond_support": _has_peak_between(
            infrared_peaks, 1000, 1330
        )
        or _has_peak_between(carbon_shifts, 49, 95),
        "nitrile_support": _has_peak_between(infrared_peaks, 2200, 2285)
        or _has_peak_between(carbon_shifts, 116, 121),
        "aldehyde_proton_support": _has_peak_between(proton_shifts, 9.3, 10.2),
    }


# Keep a neighbor-voted group only if the query spectrum is consistent with it.
# Groups absent here pass on the neighbor vote alone; groups without a reliable
# diagnostic signal are conservatively omitted.
FUNCTIONAL_GROUP_SPECTRAL_GATES = {
    "arene": lambda support, _halogen_cue: support["aromatic_support"],
    "ketone": lambda support, _halogen_cue: support["carbonyl_support"],
    "aldehyde": lambda support, _halogen_cue: support["carbonyl_support"]
    and support["aldehyde_proton_support"],
    "carboxylic_acid": lambda support, _halogen_cue: support[
        "carbonyl_support"
    ]
    and (
        support["carboxyl_carbon_support"]
        or support["heteroatom_hydrogen_stretch"]
    ),
    "ester": lambda support, _halogen_cue: support["carbonyl_support"]
    and support["carbon_heteroatom_single_bond_support"],
    "amide": lambda support, _halogen_cue: support["carbonyl_support"],
    "alcohol": lambda support, _halogen_cue: support[
        "heteroatom_hydrogen_stretch"
    ]
    and support["carbon_heteroatom_single_bond_support"],
    "ether": lambda support, _halogen_cue: support[
        "carbon_heteroatom_single_bond_support"
    ],
    "amine": lambda support, _halogen_cue: support[
        "heteroatom_hydrogen_stretch"
    ],
    "nitrile": lambda support, _halogen_cue: support["nitrile_support"],
    "haloalkane": lambda _support, _halogen_cue: False,
    "acyl_halide": lambda _support, _halogen_cue: False,
    "alkene": lambda _support, _halogen_cue: False,
}
