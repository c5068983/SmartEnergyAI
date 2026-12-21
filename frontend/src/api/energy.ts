import { apiRequest, buildQuery } from './client'

import type {
  DatasetSplit,
  HouseholdList,
  HouseholdDates,
  HouseholdHistory,
  ActualConsumption,
  HouseholdForecast,
    HouseholdClassification,
  ForecastParameters,
    TariffSchedule,
    HouseholdCost,
    ApplianceRequest,
ApplianceOptimisation,
    RecommendationRequest,
    RecommendationResponse,
} from '../types/energy'


const BASE_URL = '/api/energy/households/'


function householdUrl(
  householdId: string,
  endpoint: string
): string {
  return (
    BASE_URL +
    encodeURIComponent(householdId) +
    '/' +
    endpoint +
    '/'
  )
}


export const energyApi = {

  getHouseholds(
    split: DatasetSplit,
    signal?: AbortSignal
  ) {
    return apiRequest<HouseholdList>(
      BASE_URL + buildQuery({ split }),
      { signal }
    )
  },

    getClassification(
      householdId: string,
      forecastDate: string,
      split: DatasetSplit
    ) {
      return apiRequest<HouseholdClassification>(
        householdUrl(householdId, 'classification') +
          buildQuery({
            forecast_date: forecastDate,
            split,
          })
      )
    },

    optimiseAppliance(
      householdId: string,
      parameters: ApplianceRequest
    ) {
      return apiRequest<ApplianceOptimisation>(
        householdUrl(
          householdId,
          'appliance/optimise'
        ),
        {
          method: 'POST',
          body: parameters,
        }
      )
    },

  getAvailableDates(
    householdId: string,
    split: DatasetSplit,
    signal?: AbortSignal
  ) {
    return apiRequest<HouseholdDates>(
      householdUrl(householdId, 'dates') +
        buildQuery({ split }),
      { signal }
    )
  },

  getHistory(
    householdId: string,
    forecastDate: string,
    split: DatasetSplit
  ) {
    return apiRequest<HouseholdHistory>(
      householdUrl(householdId, 'history') +
        buildQuery({
          forecast_date: forecastDate,
          split,
        })
    )
  },

  getActualConsumption(
    householdId: string,
    forecastDate: string,
    split: DatasetSplit
  ) {
    return apiRequest<ActualConsumption>(
      householdUrl(householdId, 'actual') +
        buildQuery({
          forecast_date: forecastDate,
          split,
        })
    )
  },

  getForecast(
    householdId: string,
    parameters: ForecastParameters
  ) {
    return apiRequest<HouseholdForecast>(
      householdUrl(householdId, 'forecast') +
        buildQuery({
          forecast_date: parameters.forecast_date,
          split: parameters.split,
          model: parameters.model,
        })
    )
  },
    generateRecommendations(
      householdId: string,
      parameters: RecommendationRequest
    ) {
      return apiRequest<RecommendationResponse>(
        householdUrl(householdId, 'recommendations'),
        {
          method: 'POST',
          body: parameters,
        }
      )
    },
  saveForecast(
    householdId: string,
    parameters: ForecastParameters
  ) {
    return apiRequest<{ history_id: number }>(
      householdUrl(householdId, 'forecast/save'),
      {
        method: 'POST',
        body: parameters,
      }
    )
  },

    getTariff(
  householdId: string,
  forecastDate: string,
  split: DatasetSplit
) {
  return apiRequest<TariffSchedule>(
    householdUrl(householdId, 'tariff') +
      buildQuery({
        forecast_date: forecastDate,
        split,
      })
  )
},

getCosts(
  householdId: string,
  parameters: ForecastParameters
) {
  return apiRequest<HouseholdCost>(
    householdUrl(householdId, 'cost') +
      buildQuery({
        forecast_date: parameters.forecast_date,
        split: parameters.split,
        model: parameters.model,
      })
  )
},
}