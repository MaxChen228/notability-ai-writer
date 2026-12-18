"""Route 2 online handwriting generation. Light modules only: torch-based models are imported by their own module.

trajectories (CURRENT codec, also used by Route 1) · latex_tokenizer (CURRENT text frontend) ·
ar_transformer (EXPERIMENTAL, untrained) · flow_dit_v2 (IN PROGRESS) · mono_ink (EXPERIMENTAL pretrain).
The current inference backend (v1 DiffInk InkVAE+InkDiT) lives in scripts/route2/generate_route2.py.
"""
