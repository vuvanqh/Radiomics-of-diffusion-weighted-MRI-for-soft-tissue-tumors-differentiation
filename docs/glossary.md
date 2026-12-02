# Glossary

Plain-language definitions of the imaging and biology terms used in the code and documents.

**MRI (magnetic resonance imaging).** A scanner that produces 3D pictures of the body without radiation.
Different MRI settings ("sequences") highlight different tissue properties.

**Diffusion-weighted imaging (DWI).** An MRI sequence sensitive to how easily water molecules move around
in tissue. The scanner takes several such images with different strengths of this sensitivity.

**ADC (apparent diffusion coefficient).** A number computed for every point from the DWI images: roughly,
*how freely water moves there*. Units here are 10⁻⁶ mm²/s, so a stored value of 1500 means 1.5 × 10⁻³ mm²/s.
- **Low ADC** (e.g. 500–1000): water is hindered, typically because cells are densely packed.
- **High ADC** (e.g. 2000–3000+): water moves freely, as in fluid, cysts, or loose watery tissue.
- Pure water at body temperature is about 3000. Values cannot be zero or negative physically.

ADC is an *estimate*: it is fitted from noisy images, so it has measurement noise (often 5–10%), and where the
fit fails the software writes a placeholder (0, −1, or a negative number). Those are *missing measurements*.

**Voxel.** A 3D pixel: the small box of tissue that one number in the image describes.

**Voxel spacing.** The physical size of a voxel in millimeters along each axis, e.g. 1.4 × 1.4 × 6.0 mm.
MRI voxels are often much thicker in one direction (the **slice thickness**) than in the other two
(**in-plane**). Code note: SimpleITK reports spacing as (x, y, z) but NumPy arrays are indexed (z, y, x).

**Slice.** One 2D layer of a 3D scan. A scan with 30 slices of 6 mm covers 180 mm along that axis.

**Oblique / direction matrix.** Scans are not always aligned with the body's standard axes; the direction
matrix records how the scan's grid is rotated in physical space. "Oblique" means rotated.

**Segmentation / tumor mask.** A second image of the same grid where each voxel says which structure it belongs
to. In this dataset label `1` is the tumor; we use `mask == 1` as the *anatomical tumor mask*.

**Valid-ADC mask.** The tumor voxels whose ADC value is usable: after resampling, at least half of the voxel's
interpolated value comes from real measurements rather than placeholders. Always a subset of the tumor mask.

**Resampling / interpolation.** Re-computing an image on a new voxel grid. Values between the original sample
points are estimated (*interpolated*). Finer grids add estimated samples, not new biological detail.

**Mask-normalized linear interpolation.** Estimates a new voxel as the distance-weighted average of its nearest original voxels, counting only those with a real ADC measurement. Used for ADC; it never produces values outside the measured range.
**Nearest-neighbor interpolation** copies the value of the closest original voxel; it is used for masks
because a mask is a category, and averaging "inside" and "outside" would be meaningless.

**Habitat.** A sub-region of a tumor grouped by a rule, here either by ADC value (voxels with similar water
mobility) or by depth below the tumor surface. Habitats are *defined regions*, not confirmed tissue types:
naming one "necrotic" or "viable" would need tissue samples (histopathology) taken from the same location.

**Necrosis / viable tissue.** Necrotic tissue is dead tissue, common in the center of fast-growing tumors; it
often has high ADC because broken-down cells no longer restrict water. Viable tissue is living tumor, often
denser, often lower ADC. These are tendencies, not rules.

**Soft-tissue tumor / sarcoma.** Tumors of muscle, fat, connective tissue, etc. Sarcomas are the malignant
(cancerous) ones; many soft-tissue tumors are benign. The clinical label in this dataset is benign vs malignant.

**K.** The requested number of habitats per tumor.

**Cohort.** The group of patients in the study. A *cohort-level* method learns one shared rule from training
patients; a *per-tumor* method learns a separate rule inside each tumor.

**Cross-validation fold.** One split of the patients into a training group and a held-out (test) group. With 5
folds every patient is held out exactly once.
