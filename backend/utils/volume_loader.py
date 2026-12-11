import io
import tempfile
import numpy as np

def load_volume(file_bytes, filename):
    name = filename.lower()

    if name.endswith(".npy"):
        volume = np.load(
            io.BytesIO(file_bytes),
            allow_pickle=False
        )

    elif name.endswith(".nii") or name.endswith(".nii.gz"):
        import nibabel as nib

        suffix = ".nii.gz" if name.endswith(".nii.gz") else ".nii"

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=True
        ) as temp:

            temp.write(file_bytes)
            temp.flush()

            nii = nib.load(temp.name)
            arr = nii.get_fdata(dtype=np.float32)

        if arr.ndim != 3:
            raise ValueError("NIfTI volume must be 3-dimensional.")

        # Convert nibabel X,Y,Z layout to Z,Y,X slices.
        volume = np.transpose(arr, (2, 1, 0))

    else:
        raise ValueError(
            "Unsupported file. Upload .npy, .nii or .nii.gz"
        )

    volume = np.asarray(volume, dtype=np.float32)

    if volume.ndim != 3:
        raise ValueError(
            f"Expected 3D CT volume, received shape {volume.shape}"
        )

    if min(volume.shape) < 2:
        raise ValueError("CT volume dimensions are too small.")

    if not np.isfinite(volume).all():
        raise ValueError("CT volume contains NaN or infinite values.")

    return volume

