
import { useEffect, useRef, useState } from "react";

/* =========================================
   NPY FILE PARSER
========================================= */

function parseNpy(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 10) {
    throw new Error("File is too small to be a valid NPY file.");
  }

  const view = new DataView(buffer);

  // Validate NPY magic bytes
  const magicBytes = new Uint8Array(buffer, 0, 6);

  const isValidNpy =
    magicBytes[0] === 0x93 &&
    magicBytes[1] === 0x4e &&
    magicBytes[2] === 0x55 &&
    magicBytes[3] === 0x4d &&
    magicBytes[4] === 0x50 &&
    magicBytes[5] === 0x59;

  if (!isValidNpy) {
    throw new Error("Invalid NPY file. Please select a valid .npy volume.");
  }

  const major = view.getUint8(6);
  const minor = view.getUint8(7);

  let headerLength;
  let headerStart;

  if (major === 1) {
    headerLength = view.getUint16(8, true);
    headerStart = 10;
  } else if (major === 2 || major === 3) {
    if (buffer.byteLength < 12) {
      throw new Error("Incomplete NPY header.");
    }

    headerLength = view.getUint32(8, true);
    headerStart = 12;
  } else {
    throw new Error(`Unsupported NPY version: ${major}.${minor}`);
  }

  if (
    headerLength <= 0 ||
    headerStart + headerLength > buffer.byteLength
  ) {
    throw new Error("Invalid NPY header length.");
  }

  const headerEncoding = major === 3 ? "utf-8" : "latin1";

  const header = new TextDecoder(headerEncoding).decode(
    new Uint8Array(buffer, headerStart, headerLength)
  );

  // Extract dtype
  const dtypeMatch = header.match(
    /['"]descr['"]\s*:\s*['"]([^'"]+)['"]/
  );

  // Extract shape
  const shapeMatch = header.match(
    /['"]shape['"]\s*:\s*\(([^)]*)\)/
  );

  // Extract memory order
  const orderMatch = header.match(
    /['"]fortran_order['"]\s*:\s*(True|False)/
  );

  if (!dtypeMatch || !shapeMatch || !orderMatch) {
    throw new Error("Unable to read NPY header information.");
  }

  const dtype = dtypeMatch[1];

  const dimensions = shapeMatch[1]
    .split(",")
    .map(value => value.trim())
    .filter(Boolean)
    .map(Number);

  if (dimensions.length !== 3) {
    throw new Error(
      `Expected a 3D volume. Received ${dimensions.length} dimensions.`
    );
  }

  const [slices, height, width] = dimensions;

  if (
    !Number.isSafeInteger(slices) ||
    !Number.isSafeInteger(height) ||
    !Number.isSafeInteger(width) ||
    slices <= 0 ||
    height <= 0 ||
    width <= 0
  ) {
    throw new Error("Invalid CT volume dimensions.");
  }

  // Current viewer supports float32 volumes.
  if (!/^[<>=|]?f4$/.test(dtype)) {
    throw new Error(
      `Unsupported data type: ${dtype}. Expected float32.`
    );
  }

  if (orderMatch[1] === "True") {
    throw new Error(
      "Fortran-ordered NPY volumes are not supported yet."
    );
  }

  const dataOffset = headerStart + headerLength;

  const totalElements = slices * height * width;
  const expectedBytes = totalElements * 4;

  if (
    !Number.isSafeInteger(expectedBytes) ||
    dataOffset + expectedBytes > buffer.byteLength
  ) {
    throw new Error("NPY volume data is incomplete.");
  }

  let littleEndian = true;

  if (dtype.startsWith(">")) {
    littleEndian = false;
  } else if (dtype.startsWith("<") || dtype.startsWith("|")) {
    littleEndian = true;
  } else {
    littleEndian = new Uint8Array(
      new Uint32Array([1]).buffer
    )[0] === 1;
  }

  return {
    buffer,
    slices,
    height,
    width,
    dataOffset,
    littleEndian,
    dtype,
    version: `${major}.${minor}`,
  };
}

/* =========================================
   CT VIEWER COMPONENT
========================================= */

export default function CTViewer({ file }) {
  const canvasRef = useRef(null);

  const [volume, setVolume] = useState(null);
  const [sliceIndex, setSliceIndex] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  /* Load uploaded NPY volume */

  useEffect(() => {
    let cancelled = false;

    async function loadVolume() {
      setLoading(true);
      setError("");
      setVolume(null);
      setSliceIndex(0);

      try {
        if (!file) {
          throw new Error("No CT volume selected.");
        }

        if (!file.name.toLowerCase().endsWith(".npy")) {
          throw new Error(
            "Currently the viewer supports .npy files only."
          );
        }

        const buffer = await file.arrayBuffer();

        const parsedVolume = parseNpy(buffer);

        if (!cancelled) {
          setVolume(parsedVolume);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err.message);
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    loadVolume();

    return () => {
      cancelled = true;
    };
  }, [file]);

  /* Render selected CT slice */

  useEffect(() => {
    if (!volume || !canvasRef.current) return;

    const {
      buffer,
      width,
      height,
      dataOffset,
      littleEndian,
    } = volume;

    const canvas = canvasRef.current;
    const context = canvas.getContext("2d");

    canvas.width = width;
    canvas.height = height;

    const image = context.createImageData(width, height);
    const dataView = new DataView(buffer);

    const sliceSize = width * height;

    const sliceOffset =
      dataOffset + sliceIndex * sliceSize * 4;

    const values = new Float32Array(sliceSize);

    let min = Infinity;
    let max = -Infinity;

    // Read voxel values
    for (let i = 0; i < sliceSize; i++) {
      const value = dataView.getFloat32(
        sliceOffset + i * 4,
        littleEndian
      );

      values[i] = value;

      if (Number.isFinite(value)) {
        min = Math.min(min, value);
        max = Math.max(max, value);
      }
    }

    if (!Number.isFinite(min) || !Number.isFinite(max)) {
      return;
    }

    const range = max - min || 1;

    // Convert grayscale values into RGBA pixels
    for (let i = 0; i < sliceSize; i++) {
      const value = Number.isFinite(values[i])
        ? Math.max(
            0,
            Math.min(
              255,
              Math.round(((values[i] - min) / range) * 255)
            )
          )
        : 0;

      const pixel = i * 4;

      image.data[pixel] = value;
      image.data[pixel + 1] = value;
      image.data[pixel + 2] = value;
      image.data[pixel + 3] = 255;
    }

    context.putImageData(image, 0, 0);
  }, [volume, sliceIndex]);

  /* Loading state */

  if (loading) {
    return (
      <section className="panel ct-viewer">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">MEDICAL IMAGE EXPLORER</span>
            <h2>Loading CT Volume</h2>
          </div>
        </div>

        <div className="ct-image-area">
          <div className="loader"></div>
          <p>Reading CT volume...</p>
        </div>
      </section>
    );
  }

  /* Error state */

  if (error) {
    return (
      <section className="panel ct-viewer">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">MEDICAL IMAGE EXPLORER</span>
            <h2>CT Viewer</h2>
          </div>
        </div>

        <div className="error-message">
          {error}
        </div>
      </section>
    );
  }

  if (!volume) return null;

  /* Main viewer */

  return (
    <section className="panel ct-viewer">
      <div className="panel-heading">
        <div>
          <span className="eyebrow">MEDICAL IMAGE EXPLORER</span>
          <h2>Femoral CT Viewer</h2>
        </div>

        <span className="record-tag">VOLUME LOADED</span>
      </div>

      <div className="ct-image-area">
        <canvas
          ref={canvasRef}
          className="ct-canvas"
        />
      </div>

      <div className="ct-metadata">
        <span>FILE</span>
        <strong>{file.name}</strong>

        <span>VOLUME SHAPE</span>
        <strong>
          {volume.slices} × {volume.height} × {volume.width}
        </strong>

        <span>DATA TYPE</span>
        <strong>{volume.dtype}</strong>
      </div>

      <div className="slice-controls">
        <div className="slice-heading">
          <span>SLICE NAVIGATION</span>

          <strong>
            {sliceIndex + 1} / {volume.slices}
          </strong>
        </div>

        <input
          type="range"
          min="0"
          max={volume.slices - 1}
          value={sliceIndex}
          onChange={event =>
            setSliceIndex(Number(event.target.value))
          }
          className="slice-slider"
        />

        <div className="slice-buttons">
          <button
            onClick={() =>
              setSliceIndex(Math.max(0, sliceIndex - 1))
            }
            disabled={sliceIndex === 0}
          >
            ← Previous
          </button>

          <button
            onClick={() =>
              setSliceIndex(
                Math.min(volume.slices - 1, sliceIndex + 1)
              )
            }
            disabled={sliceIndex === volume.slices - 1}
          >
            Next →
          </button>
        </div>
      </div>
    </section>
  );
}
