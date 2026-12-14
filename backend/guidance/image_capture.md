# Photographing a leaf for Plantify

## What Plantify can analyse
Plantify's classifiers were trained and tested on PlantVillage-style photographs: one leaf, usually centred on a plain background, roughly 256 × 256 pixels, of the {n_crops} supported crops. Photographs that look very different from that (whole plants, cluttered field backgrounds, flowers, fruit, soil, people, animals, buildings) are outside what the system was trained on. Plantify measures how close an uploaded image is to its training photographs and may decline to give a diagnosis instead of guessing.

## How to take a suitable photo
- Photograph one leaf and let it fill most of the frame; a plain background such as a sheet of paper helps.
- Keep the leaf in focus and hold the camera steady to avoid motion blur.
- Use even daylight; avoid strong shadows, glare and very dark scenes.
- Use an image at least {min_side} pixels on its shorter side; very small, heavily compressed or blurred images are declined.
- Show the side of the leaf that has the problem and avoid heavy cropping.
These are general photography suggestions together with the system's measured input requirements. They are not agronomic advice.

## Why Plantify may decline to diagnose
- The image is unreadable, too small or too blurred to analyse reliably.
- The image does not appear to show a plant (a zero-shot check with a pretrained model, which can be wrong).
- The image does not resemble the supported crops and photo style closely enough. This can mean an unsupported crop, but also a supported crop photographed in a way the system was not trained on, such as a cluttered field scene.
- The image resembles a supported leaf, but the model cannot separate several possible conditions with enough certainty.
A refusal is not a statement that the plant is healthy or diseased.

## Prediction confidence, out-of-distribution checks and severity
Prediction confidence is the model's score for its predicted class. The out-of-distribution check asks a different question: whether the image resembles the training photographs at all. Neither one measures disease severity, which Plantify does not estimate.
