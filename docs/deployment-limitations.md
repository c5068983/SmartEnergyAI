# SmartEnergyAI Deployment Limitations

## Azure deployment

- Azure Machine Learning workspace successfully created.
- Original models registered as version 1.
- Optimised models registered as version 2.
- Managed inference endpoints blocked by university policy.
- Azure Container Registry restricted by university policy.
- App Service deployment unavailable due to policy and access restrictions.
- BF DevTest Lab environment provisioning unsuccessful.
- No enabled virtual machine gallery images available in the BF lab.

## Resource optimisation

- Original household population: 500.
- Revised household population: 175.
- Standard tariff households: 88.
- Time-of-Use tariff households: 87.
- Model artifact size reduced from 1396.65 MB to 129.38 MB.
- Approximate artifact size reduction: 90.7%.

## Alternative deployment

- Django provides machine learning inference.
- React provides the frontend.
- Docker Compose manages both application containers.
- All 1132 automated tests passed inside Docker.
- All three model scoring tests passed locally.

Azure Machine Learning is retained for model registration
and version management. Live cloud inference was not deployed.
