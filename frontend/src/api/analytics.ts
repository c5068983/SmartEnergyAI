import { apiRequest } from './client'

export interface AnalyticsReport {
  report_id: string
  title: string
  available: boolean
}

export interface AnalyticsCatalogue {
  number_of_reports: number
  number_of_available_reports: number
  reports: AnalyticsReport[]
}

export interface AnalyticsReportDetail {
  report_id: string
  title: string
  report: unknown
}

export const analyticsApi = {
  getReports(signal?: AbortSignal) {
    return apiRequest<AnalyticsCatalogue>(
      '/api/analytics/reports/',
      { signal },
    )
  },

  getReport(reportId: string, signal?: AbortSignal) {
    return apiRequest<AnalyticsReportDetail>(
      `/api/analytics/reports/${encodeURIComponent(reportId)}/`,
      { signal },
    )
  },
}