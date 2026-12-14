# Architecture corrections to the Plantify diagrams

The "Plantify Combined Architecture" diagrams define the intended components. Where a connection
is technically inconsistent, the implementation follows the corrected design below. The components
themselves (React frontend, Flask backend, MobileNetV2 / ViT / CNN / RNN training) are all kept.

| # | Diagram | Problem | Implemented design |
|---|---------|---------|--------------------|
| 1 | A single `Disease.h5` for all image models | ViT is a PyTorch/Hugging Face model and cannot be stored in or loaded from `.h5`; one file cannot hold three independent models | Three independent artifacts: ViT = Hugging Face `safetensors` directory loaded with PyTorch; MobileNetV2 and CNN = `.keras` files (Keras 3, PyTorch backend) |
| 2 | `Chatbot.h5` arrow into "Preprocess Array" (diagram 1) | Wires a text model to the image preprocessor | Two separate pipelines. Image: validate -> decode -> resize/normalise -> classifier. Text: normalise -> tokenise -> retrieval/RNN encoder. They share no code path at inference time |
| 3 | MobileNetV2 -> CNN arrow (diagram 2) | Implies the CNN depends on MobileNetV2 | MobileNetV2, CNN and ViT each have their own training script, config, checkpoint and evaluation, all on the same train/val/test split |
| 4 | Only CNN visibly feeds the backend disease model | The primary contribution (ViT) is not clearly connected | ViT is the default model served by `/api/disease/predict`; the other two are selectable (`?model=`) and used in the comparison dashboard |
| 5 | "Import Model" drawn as a runtime link from the training box | Training is an offline step | Training writes artifacts under `backend/model_weights/`; the backend loads each once at start-up (lazy, cached) |
| 6 | "RNN architecture + KCC dataset" = chatbot | A classifier/sequence encoder is not a conversational model; KCC answers are noisy and free-form | Retrieval-based question answering over real KCC records, using a GRU question encoder where it measurably helps. The answer is always a real KCC record with its source fields; if nothing is similar enough, a safe fallback message is returned. No text is generated |
| 7 | "Trained with Keras" (diagram 1) vs "Keras + PyTorch" (diagram 2) | Inconsistent | Documented as a mixed stack: PyTorch for ViT, Keras 3 (PyTorch backend) for MobileNetV2/CNN/RNN |
| 8 | Result page appears to receive output directly from the preprocessing block | Preprocessing does not produce predictions | Flow is: React -> Flask route -> validator -> preprocessing -> model -> recommendation service -> JSON -> React result page. Recommendations are looked up from a separate disease-information store and never influence the prediction |
