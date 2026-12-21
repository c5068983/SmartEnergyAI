import { apiRequest, requestJson } from './client'

import type {
  DatasetSplit,
  ForecastSelection,
  HouseholdForecast,
  RecommendationResponse,
} from '../types/energy'


export type HistoryKind = 'forecast' | 'recommendation'

export interface HistoryEntry {
  id: number
  kind: HistoryKind
  household_id: string
  forecast_date: string
  dataset_split: DatasetSplit
  model: ForecastSelection
  created_at: string
}

export interface HistoryList {
  total: number
  limit: number
  offset: number
  history: HistoryEntry[]
}

export type HistoryDetail =
  | (HistoryEntry & {
      kind: 'forecast'
      parameters: Record<string, unknown>
      result: HouseholdForecast
    })
  | (HistoryEntry & {
      kind: 'recommendation'
      parameters: Record<string, unknown>
      result: RecommendationResponse
    })


export const historyApi = {

  getHistory(
    kind: HistoryKind | '',
    limit = 20,
    offset = 0,
    signal?: AbortSignal,
  ) {

    const query = new URLSearchParams({
      limit: String(limit),
      offset: String(offset),
    })

    if (kind) {
      query.set('kind', kind)
    }

    return apiRequest<HistoryList>(
      `/api/energy/history/?${query.toString()}`,
      { signal },
    )
  },

  getDetail(id: number, signal?: AbortSignal) {

    return apiRequest<HistoryDetail>(
      `/api/energy/history/${id}/`,
      { signal },
    )
  },

  deleteEntry(id: number) {

    return requestJson<unknown>(
      `/api/energy/history/${id}/`,
      { method: 'DELETE' },
    )
  },
}