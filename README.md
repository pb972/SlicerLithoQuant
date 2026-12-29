# LithoQuant

LithoQuant measures kidney stone volume and attenuation on noncontrast CT in 3D Slicer. Researchers can inspect each candidate in three planes, adjust the segmentation and compare the original automatic result with the reviewed total for each kidney.

**Research prototype · 2.0.0 alpha 54 · Not for diagnosis, treatment decisions or surgical planning.**

![Phase selection in 3D Slicer using a synthetic phantom](Docs/Phases.png)

The screenshot uses synthetic data. The previews are sampled independently and are not registered.

## Install from source
1. Download and extract this repository. In Slicer 5.12.4, open Edit → Application Settings → Modules → Additional module paths. Add the directory containing LithoQuant.py, remove older LithoQuant paths and restart.
2. Open Urology → LithoQuant. Select English or Polish. Opening the module on startup is optional.
3. For automatic anatomy segmentation, install [TotalSegmentator](https://github.com/lassoan/SlicerTotalSegmentator) separately and run its total task first. Review its dependency and model terms. Alternatively supply a compatible full anatomical segmentation. The extension does not redistribute model weights.

## First measurement
1. Use a de-identified study on local storage. Choose an empty output folder and a pseudonymous case code in advanced options.
2. Import a DICOM folder. Verify the study, noncontrast series and HU calibration. Select an optional delayed phase only for experimental collecting system review.
3. Confirm to run the analysis. The automatic detector uses a 250 HU threshold on a 0.5 mm isotropic analysis grid. Review both kidneys and all candidates for missed stones, bone and other calcifications. A plus sign marks inclusion in the current sum. A minus sign marks exclusion.
4. Review the CSV and segmentation in the output folder. Truncated findings can be incomplete even after manual inclusion. Keep original automatic measurements separate from manual adjustments. The optional contrast filter requires visual verification of registration and filling.

## Privacy and support
DICOM files, logs, screenshots and optional demographic CSV fields can identify individuals. Keep these out of GitHub. Report reproducible problems using only synthetic examples and include the Slicer version and operating system.

[English guide](QUICK_START_EN.txt) · [Instrukcja po polsku](INSTRUKCJA_LQ.txt)

Developed by Piotr Bryniarski, MD, PhD, with assistance from ChatGPT.

## License

Required Notice: Copyright (c) 2026 Piotr Bryniarski

LithoQuant is distributed under the [PolyForm Noncommercial License 1.0.0](LICENSE.txt) to support free noncommercial research while reserving commercial licensing opportunities. See the license for permitted purposes, including qualifying organizations. For uses outside those terms, contact Piotr Bryniarski for separate permission. Third-party software and models retain their own licenses.
