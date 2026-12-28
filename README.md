# SmartEnergyAI

AI-Based Household Electricity Consumption Forecasting and
Intelligent Energy Management System.

## Overview

SmartEnergyAI uses machine learning and rule-based reasoning
to forecast household electricity consumption and support
intelligent energy management.

The system represents a simulated community of 175 households:
88 Standard tariff and 87 Time-of-Use tariff households.

## Technologies

- Python 3.12
- Django
- React and TypeScript
- PyTorch
- scikit-learn
- SQLite
- Nginx
- Docker and Docker Compose
- Azure Machine Learning

## Artificial Intelligence

- Convolutional Neural Network (CNN)
- Random Forest Regression
- Gradient Boosting Classification
- Forward Chaining

## Deployment Architecture

React frontend -> Nginx -> Django API -> AI models

Azure Machine Learning is used for model registration and
version management. Live inference runs in the Django backend.

## Running the demonstration

The separate demonstration ZIP includes the trained models
and required processed datasets. A GitHub source-code clone
alone does not include these large artifacts.

### Requirements

- Docker Desktop with Docker Compose
- Internet connection for the initial image build
- Recommended: at least 4 GB available RAM and 8 GB free disk space

### Setup

1. Extract the demonstration ZIP.
2. Open a terminal inside the extracted project directory.
3. Copy .env.example to .env.
4. Generate a unique Django secret key using:

   docker run --rm python:3.12-slim python -c "import secrets; print(secrets.token_urlsafe(48))"

5. Set DJANGO_SECRET_KEY in .env to the generated value.
6. Start Docker Desktop.
7. Run:

   docker compose up -d --build

8. Open http://localhost:8080

No Azure credentials or external database are required.

### Health check

Open http://localhost:8080/api/health/

### Stop the application

    docker compose down

## Testing

1132 automated tests passed inside the Docker backend.

Run the tests using:

    docker compose exec -T backend python -m pytest tests/unit tests/integration/ai tests/integration/services tests/integration/backend -q -p no:cacheprovider

## Dataset attribution

UK Power Networks, Low Carbon London project.
SmartMeter Energy Consumption Data in London Households.
Published through London Datastore under Creative Commons Attribution.

https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d

The original dataset was filtered, cleaned, feature-engineered
and transformed into training, validation and test datasets.

## Deployment limitations

University Azure policies and access restrictions prevented
live managed inference and public application hosting.

See docs/deployment-limitations.md for details.

## Application User Guide

1. Open http://localhost:8080 after starting Docker.
2. Register an account or log in.
3. Configure household preferences, electricity tariffs and budget settings.
4. Select a household and an available historical date.
5. Generate electricity consumption forecasts using CNN and Random Forest.
6. Review consumption classification using Gradient Boosting.
7. Open Recommendations to view tariff-aware appliance scheduling and estimated electricity costs.
8. Expand the forward chaining inference trace to inspect activated rules and inferred facts.
9. Use History and Analytics to review previous results.

### Recommended Demonstration Scenario

Select a Time-of-Use household and 14 November 2013
to demonstrate tariff-aware recommendations and
explainable forward chaining.

## Source Code and Development History

- Repository: https://github.com/c5068983/SmartEnergyAI
- Contributors: https://github.com/c5068983/SmartEnergyAI/graphs/contributors
- Commit history: https://github.com/c5068983/SmartEnergyAI/commits/main/
- Version tags: https://github.com/c5068983/SmartEnergyAI/tags

The final implementation uses 175 selected households.
Earlier versions represent intermediate development stages.

