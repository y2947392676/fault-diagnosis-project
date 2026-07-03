from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    # Paths
    project_root: str = str(Path(__file__).resolve().parent)
    zip_data_path: str = r"D:\pythonProject\bearing_fault_project\轴承数据.zip"
    data_dir: str = ""
    train_file: str = "train.xls"
    test_file: str = "test_data.xls"
    output_dir: str = r"D:\pythonProject\bearing_fault_project\outputs"

    # Data schema
    id_col: str = "id"
    label_col: str = "label"
    sequence_length: int = 6000
    n_classes: int = 10

    # CV / leakage control
    seed: int = 42
    n_splits: int = 5
    repeated_cv_repeats: int = 5
    cv_strategy: str = "stratified_group_kfold"
    group_by_exact_duplicate: bool = True
    drop_exact_duplicates_for_full_training: bool = False

    # Training
    epochs: int = 24
    batch_size: int = 64
    learning_rate: float = 8e-4
    weight_decay: float = 1.5e-4
    early_stop_patience: int = 7
    scheduler_patience: int = 4
    scheduler_factor: float = 0.5
    grad_clip_norm: float = 5.0
    num_workers: int = 0
    use_amp: bool = True

    # Loss / imbalance control
    label_smoothing: float = 0.01
    class_weight_power: float = 0.5
    use_weighted_sampler: bool = True
    sampler_power: float = 0.5

    # Data augmentation (moderate, train only)
    aug_noise_std: float = 0.002
    aug_scale_std: float = 0.01
    aug_shift_max: int = 8
    aug_mask_prob: float = 0.08
    aug_mask_len: int = 24

    # Multi-scale convolution module
    ms_kernel_sizes: tuple[int, ...] = (3, 5, 7)
    ms_branch_channels: int = 16
    ms_pool_size: int = 4
    fusion_out_channels: int = 32
    fusion_kernel_size: int = 3
    fusion_pool_size: int = 2

    # Temporal modeling
    lstm_hidden_size: int = 32
    lstm_layers: int = 1
    dropout: float = 0.20
    bidirectional: bool = False
    embedding_dim: int = 64

    # LDA + SVM (kept unchanged in method)
    svm_c: float = 1.5
    svm_gamma: str = "scale"
    lda_components: int = 7

    project_name: str = "multiscale_cnn_lstm_attention_lda_svm_stable"

    def root_path(self) -> Path:
        return Path(self.project_root)

    def resolve_zip_path(self) -> Path:
        candidates = []
        if self.zip_data_path:
            candidates.append(Path(self.zip_data_path))
        candidates.extend([
            self.root_path() / "轴承数据.zip",
            self.root_path() / "data" / "轴承数据.zip",
        ])
        for p in candidates:
            if p.exists():
                return p
        return Path(self.zip_data_path) if self.zip_data_path else candidates[0]

    def resolve_data_dir(self) -> Path:
        candidates = []
        if self.data_dir:
            candidates.append(Path(self.data_dir))
        candidates.extend([
            self.root_path(),
            self.root_path() / "data",
        ])
        for p in candidates:
            if p.exists() and (p / self.train_file).exists() and (p / self.test_file).exists():
                return p
        return Path(self.data_dir) if self.data_dir else self.root_path()

    def output_path(self) -> Path:
        p = Path(self.output_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p