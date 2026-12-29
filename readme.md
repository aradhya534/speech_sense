# SpeechSense 🎙️

**Production-oriented Speech Emotion Recognition using Deep Learning and MLOps.**

SpeechSense is an end-to-end machine learning project designed to recognize emotional expressions from speech audio.

The project explores traditional machine learning, custom deep learning architectures and pretrained speech representation models, alongside reproducible experimentation and production deployment.

## Objectives

- Extract acoustic features using MFCCs and Mel spectrograms.
- Develop CNN and CNN-LSTM architectures.
- Experiment with pretrained wav2vec 2.0 representations.
- Track experiments and manage models using MLflow.
- Version datasets and pipelines using DVC.
- Build a REST inference API using FastAPI.
- Containerize services using Docker.
- Automate testing and deployment using GitHub Actions.
- Deploy a non-commercial demonstration on AWS.
- Monitor inference performance and data drift.

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python |
| Audio processing | Librosa, SoundFile |
| Deep learning | PyTorch |
| Experiment tracking | MLflow |
| Data versioning | DVC |
| API | FastAPI |
| Dashboard | Streamlit |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Cloud | AWS |
| Monitoring | Prometheus, Grafana, Evidently |

## Datasets

- RAVDESS — primary development dataset.
- TESS — external evaluation dataset.

The RAVDESS dataset is used under its applicable non-commercial licence terms.

Dataset attribution:

Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). https://doi.org/10.1371/journal.pone.0196391

## Project Status

- [x] Project architecture defined
- [x] Initial development environment
- [ ] Dataset ingestion and validation
- [ ] Feature engineering
- [ ] Baseline model development
- [ ] Deep learning experimentation
- [ ] Experiment tracking and model registry
- [ ] API development
- [ ] Dockerization and CI/CD
- [ ] AWS deployment
- [ ] Monitoring

## Project Disclaimer

SpeechSense estimates vocal emotional expressions from audio. Its predictions should not be interpreted as verified measurements of a person's internal emotional state.