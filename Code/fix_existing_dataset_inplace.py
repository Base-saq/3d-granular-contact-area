import argparse
import glob
import os
import time
import numpy as np
import pandas as pd
from scipy import ndimage as ndi


def align_watershed_to_metadata(
    ws_vol: np.ndarray, meta_df: pd.DataFrame
) -> np.ndarray:
  """Maps arbitrary watershed marker IDs to ground-truth `label_id` (1..N)."""
  max_ws = int(ws_vol.max())
  ws_to_gt = np.zeros(max_ws + 1, dtype=np.int32)

  for _, row in meta_df.iterrows():
    gt_id = int(row["label_id"])
    cz = np.clip(int(round(row["z"])), 0, ws_vol.shape[0] - 1)
    cy = np.clip(int(round(row["y"])), 0, ws_vol.shape[1] - 1)
    cx = np.clip(int(round(row["x"])), 0, ws_vol.shape[2] - 1)
    w_id = int(ws_vol[cz, cy, cx])
    if w_id > 0:
      ws_to_gt[w_id] = gt_id

  used_gt = set(ws_to_gt[ws_to_gt > 0].tolist())
  all_gt = [
      int(i) for i in meta_df["label_id"].tolist() if int(i) not in used_gt
  ]
  for w_id in range(1, max_ws + 1):
    if ws_to_gt[w_id] == 0 and all_gt:
      ws_to_gt[w_id] = all_gt.pop(0)

  return ws_to_gt[ws_vol]


def compute_node_features_from_watershed(
    ws_aligned: np.ndarray, num_particles: int
) -> np.ndarray:
  features = np.zeros((num_particles, 5), dtype=np.float32)
  slices = ndi.find_objects(ws_aligned, max_label=num_particles)

  for label_id in range(1, num_particles + 1):
    idx = label_id - 1
    sl = slices[idx]
    if sl is None:
      continue

    z0, z1 = max(0, sl[0].start - 1), min(ws_aligned.shape[0], sl[0].stop + 1)
    y0, y1 = max(0, sl[1].start - 1), min(ws_aligned.shape[1], sl[1].stop + 1)
    x0, x1 = max(0, sl[2].start - 1), min(ws_aligned.shape[2], sl[2].stop + 1)
    sub = ws_aligned[z0:z1, y0:y1, x0:x1] == label_id

    vol = float(np.count_nonzero(sub))
    if vol == 0:
      continue

    padded = np.pad(sub, 1, mode="constant", constant_values=False)
    faces = (
        np.count_nonzero(padded[1:-1, 1:-1, 1:-1] ^ padded[:-2, 1:-1, 1:-1])
        + np.count_nonzero(padded[1:-1, 1:-1, 1:-1] ^ padded[1:-1, :-2, 1:-1])
        + np.count_nonzero(padded[1:-1, 1:-1, 1:-1] ^ padded[1:-1, 1:-1, :-2])
    )
    surf_area = (4.0 / 3.0) * float(faces)
    eq_diam = (6.0 * vol / np.pi) ** (1.0 / 3.0)

    coords = np.argwhere(sub).astype(np.float64)
    if len(coords) >= 4:
      cov = np.cov(coords, rowvar=False)
      eigvals = np.clip(np.linalg.eigvalsh(cov), 1e-6, None)
      major_len = float(2.0 * np.sqrt(5.0 * eigvals[-1]))
      minor_len = float(2.0 * np.sqrt(5.0 * eigvals[0]))
    else:
      major_len = eq_diam
      minor_len = eq_diam

    features[idx] = [vol, surf_area, eq_diam, major_len, minor_len]

  return features


def extract_dual_particle_patch(
    volume: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    id1: int,
    id2: int,
    patch_size: int = 48,
) -> np.ndarray:
  """Extracts a 48^3 patch centered on the contact midpoint from the watershed volume."""
  midpoint = np.round((c1 + c2) / 2.0).astype(int)
  half_size = patch_size // 2
  z, y, x = midpoint

  z_min, z_max = max(0, z - half_size), min(volume.shape[0], z + half_size)
  y_min, y_max = max(0, y - half_size), min(volume.shape[1], y + half_size)
  x_min, x_max = max(0, x - half_size), min(volume.shape[2], x + half_size)

  raw_patch = volume[z_min:z_max, y_min:y_max, x_min:x_max]
  patch = np.zeros((patch_size, patch_size, patch_size), dtype=np.float32)

  pz_min = half_size - (z - z_min)
  pz_max = pz_min + (z_max - z_min)
  py_min = half_size - (y - y_min)
  py_max = py_min + (y_max - y_min)
  px_min = half_size - (x - x_min)
  px_max = px_min + (x_max - x_min)

  binary_crop = ((raw_patch == id1) | (raw_patch == id2)).astype(np.float32)
  patch[pz_min:pz_max, py_min:py_max, px_min:px_max] = binary_crop
  return patch


def repair_split_directory(split_dir: str, rebuild_patches: bool = True):
  """Repairs all phantoms inside a single split folder (Train, Val, or Test)."""
  import torch
  from torch_geometric.data import Data

  ws_files = sorted(glob.glob(os.path.join(split_dir, "phantom_*_watershed.npy")))
  if not ws_files:
    print(f"No watershed files found in {split_dir}. Skipping.")
    return

  print(f"\n=== Repairing {len(ws_files)} phantoms in {split_dir} ===")
  t0 = time.time()

  for idx, ws_file in enumerate(ws_files, start=1):
    prefix = ws_file.replace("_watershed.npy", "")
    meta_file = f"{prefix}_metadata.csv"
    contacts_file = f"{prefix}_contacts.csv"
    graph_file = f"{prefix}_graph.pt"
    patches_file = f"{prefix}_patches.pt"

    if not (os.path.exists(meta_file) and os.path.exists(contacts_file)):
      print(f"  [!] Missing metadata or contacts for {prefix}. Skipping.")
      continue

    ws_vol = np.load(ws_file)
    meta_df = pd.read_csv(meta_file)
    contacts_df = pd.read_csv(contacts_file)
    num_particles = len(meta_df)

    # 1. Align watershed IDs to metadata label_id (1..N) and save in-place
    ws_aligned = align_watershed_to_metadata(ws_vol, meta_df)
    np.save(ws_file, ws_aligned)

    # 2. Compute 5 node features from aligned watershed volume
    node_features = compute_node_features_from_watershed(
        ws_aligned, num_particles
    )
    x_tensor = torch.tensor(node_features, dtype=torch.float32)

    # 3. Build edge tensors & optional watershed-based 48^3 patches
    meta_indexed = meta_df.set_index("label_id")
    u_list = (contacts_df["source_id"].values.astype(np.int64) - 1).tolist()
    v_list = (contacts_df["target_id"].values.astype(np.int64) - 1).tolist()

    r_u = meta_indexed.loc[contacts_df["source_id"], "expanded_radius"].values
    r_v = meta_indexed.loc[contacts_df["target_id"], "expanded_radius"].values
    mean_r = 0.5 * (r_u + r_v)

    edge_features = np.column_stack([
        contacts_df["distance"].values,
        contacts_df["overlap_depth"].values,
        mean_r,
    ]).astype(np.float32)
    edge_targets = (
        contacts_df["exact_contact_area"].values.reshape(-1, 1).astype(np.float32)
    )

    edge_index = torch.tensor([u_list, v_list], dtype=torch.long)
    mp_edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    edge_attr = torch.tensor(edge_features, dtype=torch.float32)
    edge_y = torch.tensor(edge_targets, dtype=torch.float32)

    graph_data = Data(
        x=x_tensor,
        edge_index=edge_index,
        mp_edge_index=mp_edge_index,
        edge_attr=edge_attr,
        y=edge_y,
    )
    torch.save(graph_data, graph_file)

    if rebuild_patches:
      patch_list = []
      for _, row in contacts_df.iterrows():
        id1, id2 = int(row["source_id"]), int(row["target_id"])
        c1 = meta_indexed.loc[id1, ["z", "y", "x"]].values.astype(np.float64)
        c2 = meta_indexed.loc[id2, ["z", "y", "x"]].values.astype(np.float64)
        p = extract_dual_particle_patch(
            ws_aligned, c1, c2, id1, id2, patch_size=48
        )
        patch_list.append(p)
      patches_tensor = torch.tensor(
          np.array(patch_list), dtype=torch.float32
      ).unsqueeze(1)
      torch.save(patches_tensor, patches_file)

    if idx % 10 == 0 or idx == len(ws_files):
      elapsed = time.time() - t0
      print(
          f"  [{idx:3d}/{len(ws_files)}] Repaired {os.path.basename(prefix)} "
          f"| x: {tuple(x_tensor.shape)} | edges: {edge_index.shape[1]} "
          f"| elapsed: {elapsed:.1f}s"
      )


def main():
  parser = argparse.ArgumentParser(
      description="In-place repair of Watershed IDs, PyG Graphs, and 3D Patches."
  )
  parser.add_argument(
      "--data-dir",
      type=str,
      default=r"C:\Users\sadik\PHC-351 Project\Data",
      help="Root data directory containing Train, Val, and Test folders.",
  )
  parser.add_argument(
      "--skip-patches",
      action="store_true",
      help="If set, only repairs watershed.npy and graph.pt (takes ~1 min total).",
  )
  args = parser.parse_args()

  for split in ["Train", "Val", "Test"]:
    split_path = os.path.join(args.data_dir, split)
    if os.path.exists(split_path):
      repair_split_directory(split_path, rebuild_patches=not args.skip_patches)


if __name__ == "__main__":
  main()