export type DatasetSplit =
  | 'train'
  | 'validation'
  | 'test'

export type ForecastModel =
  | 'cnn'
  | 'random_forest'
  | 'baseline'

export type ForecastSelection =
  | ForecastModel
  | 'both'

export const MODEL_LABELS: Record<ForecastSelection, string> = {
  cnn: 'CNN',
  random_forest: 'Random Forest',
  baseline: 'Persistence Baseline',
  both: 'CNN + Random Forest',
}

export const MODEL_COLOURS: Record<ForecastModel, string> = {
  cnn: '#087F5B',
  random_forest: '#5364CC',
  baseline: '#D97706',
}

export interface Household {
  household_id: string
  available_days: number
}

export interface HouseholdList {
  split: DatasetSplit
  total_households: number
  households: Household[]
}

export interface HouseholdDates {
  household_id: string
  split: DatasetSplit
  total_available_days: number
  available_dates: string[]
}

export interface HouseholdHistory {
  household_id: string
  forecast_date: string
  forecast_start: string
  split: DatasetSplit
  number_of_readings: number
  history: number[]
  previous_day_consumption_kwh: number
}

export interface ActualConsumption {
  household_id: string
  forecast_date: string
  actual_consumption: number[]
  actual_total_kwh: number
}

export interface ForecastInterval {
  interval: number
  time: string
  predicted_consumption_kwh: number
}

export interface ForecastSummary {
  total_consumption_kwh: number
  average_consumption_kwh: number
  maximum_consumption_kwh: number
  minimum_consumption_kwh: number
  peak_interval: number
  minimum_interval: number
}

export interface ModelForecast {
  model: ForecastModel
  model_name: string
  model_type: string
  predictions: number[]
  intervals: ForecastInterval[]
  summary: ForecastSummary
}

export interface HouseholdForecast {
  status: string
  household_id: string
  forecast_date: string
  forecast_start: string
  dataset_split: DatasetSplit
  selected_model: ForecastSelection
  forecast_horizon_hours: number
  interval_minutes: number
  number_of_predictions_per_model: number
  unit: string
  time_zone: string
  previous_day_consumption_kwh: number
  forecasts: Partial<Record<ForecastModel, ModelForecast>>
}

export interface ForecastParameters {
  forecast_date: string
  split: DatasetSplit
  model: ForecastSelection
}


// ==================================================
// ELECTRICITY TARIFF TYPES
// ==================================================

export interface TariffInterval {
  interval: number
  time: string
  tariff_level: string
  price_gbp_per_kwh: number
  price_pence_per_kwh: number
}

export interface TariffSummary {
  minimum_price_gbp_per_kwh: number
  maximum_price_gbp_per_kwh: number
  average_price_gbp_per_kwh: number
  price_difference_gbp_per_kwh: number
  has_price_variation: boolean
  cheapest_intervals: number[]
  most_expensive_intervals: number[]
}

export interface TariffSchedule {
  household_id: string
  forecast_date: string
  dataset_split: DatasetSplit
  tariff_type: 'Std' | 'ToU'
  currency: string
  time_zone: string
  interval_minutes: number
  number_of_intervals: number
  prices: number[]
  intervals: TariffInterval[]
  summary: TariffSummary
}


// ==================================================
// ELECTRICITY COST TYPES
// ==================================================

export interface CostInterval {
  interval: number
  time: string
  tariff_level: string
  consumption_kwh: number
  price_gbp_per_kwh: number
  cost_gbp: number
  cost_pence: number
}

export interface CostSummary {
  total_cost_gbp: number
  total_cost_pence: number
  average_interval_cost_gbp: number
  maximum_interval_cost_gbp: number
  minimum_interval_cost_gbp: number
  highest_cost_interval: number
  lowest_cost_interval: number
  total_consumption_kwh: number
  effective_price_gbp_per_kwh: number | null
}

export interface TariffBreakdown {
  number_of_intervals: number
  consumption_kwh: number
  cost_gbp: number
}

export interface ModelCostEstimate {
  model_name: string
  summary: CostSummary
  tariff_breakdown: Record<string, TariffBreakdown>
  intervals: CostInterval[]
}

export interface HouseholdCost {
  status: string
  household_id: string
  forecast_date: string
  dataset_split: DatasetSplit
  selected_model: ForecastSelection
  tariff_type: 'Std' | 'ToU'
  currency: string
  time_zone: string
  includes_standing_charge: boolean
  tariff_summary: TariffSummary
  cost_estimates: Partial<
    Record<ForecastModel, ModelCostEstimate>
  >
}

// ==================================================
// CONSUMPTION CLASSIFICATION
// ==================================================

export type ConsumptionCategory =
  | 'LOW'
  | 'MEDIUM'
  | 'HIGH'

export const CATEGORY_COLOURS:
  Record<ConsumptionCategory, string> = {
    LOW: '#087F5B',
    MEDIUM: '#D97706',
    HIGH: '#DC2626',
  }

export interface ClassificationInterval {
  interval: number
  time: string
  class_id: number
  category: ConsumptionCategory
  confidence: number
  probabilities: Record<ConsumptionCategory, number>
}

export interface ClassificationThresholds {
  lower_threshold_kwh: number
  upper_threshold_kwh: number
}

export interface ClassificationSummary {
  low_consumption_intervals: number
  medium_consumption_intervals: number
  high_consumption_intervals: number

  class_distribution_percent: Record<
    ConsumptionCategory,
    number
  >

  average_predicted_class_probability: number
  dominant_category: ConsumptionCategory
  high_consumption_expected: boolean
  high_consumption_times: string[]
}

export interface HouseholdClassification {
  status: string
  household_id: string
  forecast_date: string
  forecast_start: string
  dataset_split: DatasetSplit
  model: 'gradient_boosting'
  model_name: string
  selected_configuration: string
  forecast_horizon_hours: number
  interval_minutes: number
  number_of_predictions: number
  time_zone: string
  previous_day_consumption_kwh: number
  class_thresholds: ClassificationThresholds
  predictions: number[]
  categories: ConsumptionCategory[]
  class_distribution: Record<ConsumptionCategory, number>
  high_consumption_times: string[]
  intervals: ClassificationInterval[]
  summary: ClassificationSummary
  classification_note: string
}

// ==================================================
// APPLIANCE OPTIMISATION TYPES
// ==================================================

export interface ApplianceParameters {
  appliance_name: string
  energy_kwh: number
  duration_intervals: number
  original_start: number
  earliest_start: number
  latest_finish: number
}

export interface ApplianceDraft
  extends Omit<ApplianceParameters, 'energy_kwh'> {
  energy_kwh: string
}

export interface ApplianceRequest {
  forecast_date: string
  split: DatasetSplit
  appliance: ApplianceParameters
}

export interface ApplianceSchedule {
  start_interval: number
  end_interval: number
  start_time: string
  end_time: string
  duration_minutes: number
  cost_gbp: number
}

export interface ApplianceOptimisation {
  status: string
  household_id: string
  forecast_date: string
  dataset_split: DatasetSplit
  tariff_type: 'Std' | 'ToU'
  appliance_name: string
  energy_kwh: number
  duration_minutes: number
  time_zone: string
  permitted_operating_hours: {
    earliest_start: string
    latest_finish: string
  }
  original_schedule: ApplianceSchedule
  optimised_schedule: ApplianceSchedule
  evaluated_schedules: number
  potential_saving_gbp: number
  potential_saving_pence: number
  potential_saving_percent: number
  feasible_alternative_schedule: boolean
  assumption: string
}

// ==================================================
// INTELLIGENT RECOMMENDATION TYPES
// ==================================================

export interface RecommendationRequest {
  forecast_date: string
  split: DatasetSplit
  model: ForecastModel
  daily_budget: number | null
  include_classification: boolean
  flexible_appliance_available: boolean
  appliance: ApplianceParameters | null
  save_history: boolean
}

export interface EnergyRecommendation {
  fact: string
  category: string
  severity: 'warning' | 'success' | 'info'
  title: string
  message: string
  affected_times_gmt?: string[]
}

export interface ClassificationAgreementEvidence {
  class_distribution: Record<ConsumptionCategory, number>
  classification_high_intervals: number
  classification_high_tariff_intervals: number
  high_agreement_intervals: number
  high_disagreement_intervals: number
  model_agreement_percent: number
}

export interface ReasoningResult {
  number_of_rules_fired: number
  iterations: number
  rules_fired: string[]
  inferred_facts: string[]
  initial_facts?: string[]
  [key: string]: unknown
}

export interface RecommendationResponse {
  status: string
  household_id: string
  forecast_date: string
  dataset_split: DatasetSplit
  model: ForecastModel
  tariff_type: 'Std' | 'ToU'
  currency: string
  includes_standing_charge: boolean

  predicted_daily_consumption_kwh: number
  predicted_daily_cost_gbp: number
  daily_budget_gbp: number | null

  number_of_recommendations: number
  recommendations: EnergyRecommendation[]

  appliance_schedule: ApplianceOptimisation | null

  classification_enabled: boolean
  classification: HouseholdClassification | null

  evidence: {
    classification?: ClassificationAgreementEvidence
    [key: string]: unknown
  }

  reasoning: ReasoningResult
  history_id?: number
}