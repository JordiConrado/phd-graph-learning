from dataclasses import dataclass, fields, asdict, is_dataclass, MISSING
import typing
import yaml


@dataclass
class GraphCfg:
    name: str
    normalized: bool

@dataclass
class SpectralCfg:
    tolerance: float
    residual: float
    pct_saturation: float
    analyze_spectrum_symmetry: bool
    meaningful_magnitude_threshold: float
    analyze_lambda_1_multiplicity: bool
    multiplicity_tolerance: float
    analyze_degree_distribution: bool

@dataclass
class WaveletCfg:
    type: str
    Nf: int
    lpfactor: float
    normalize: bool

@dataclass
class AtomCfg:
    support_threshold: float

@dataclass
class SignalCfg:
    type: str
    random_seed: int
    smooth_signal: bool
    upper_limit_random_signal: float

@dataclass
class EventsCfg:
    type: str
    locations: str
    degrees: list[int]
    per_degree: int
    location_seed: int
    value: float
    value_type: str
    pairs_selection: str        #
    pair_hops_min: int          # Minimum hop distance for selecting node pairs for two_node events. Only used if pairs_selection is 'closest'.
    pair_hops_max: int          # Maximum hop distance for selecting node pairs for two_node events. Only used if pairs_selection is 'closest'.
    tie_tolerance: float        # Tolerance for tie-breaking when selecting closest node pairs for two_node events or similar
    pairs_seed: int             # Seed for reproducibility of the random selection of node pairs for two_node events

@dataclass
class AtomCenter:
    node: int
    region: str
    degree: int
    role: str

@dataclass
class Config:
    graph: GraphCfg
    spectral: SpectralCfg
    wavelet: WaveletCfg
    atom_config: AtomCfg
    signal: SignalCfg
    events: EventsCfg
    atom_centers: list[AtomCenter]

    @property
    def atom_center_nodes(self):
        return [c.node for c in self.atom_centers]


def _build(cls, data, section):
    """Build a dataclass from a YAML dict; check every key and every type."""
    hints = typing.get_type_hints(cls)
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    missing = {f.name for f in fields(cls)
               if f.default is MISSING and f.default_factory is MISSING} - set(data)
    if unknown or missing:
        raise KeyError(f"[{section}] unknown keys: {sorted(unknown)}; missing keys: {sorted(missing)}")
    kwargs = {}
    for name, value in data.items():
        expected = hints[name]
        if expected is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)                       # 20 -> 20.0
        elif expected in (int, float, bool, str) and not isinstance(value, expected):
            raise TypeError(f"[{section}.{name}] expected {expected.__name__}, "
                            f"got {type(value).__name__}: {value!r}")
        kwargs[name] = value
    return cls(**kwargs)


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    hints = typing.get_type_hints(Config)
    sections = {}
    for name, cls in hints.items():
        if name == "atom_centers":
            sections[name] = [_build(AtomCenter, c, f"atom_centers[{i}]")
                              for i, c in enumerate(raw[name])]
        else:
            sections[name] = _build(cls, raw[name], name)
    cfg = Config(**sections)

    print("---Spectral Case Experiment Configuration:")
    print(yaml.dump(asdict(cfg), sort_keys=False, allow_unicode=True))
    return cfg