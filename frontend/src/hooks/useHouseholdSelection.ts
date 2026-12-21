import { useEffect, useState } from 'react'

import { energyApi } from '../api/energy'
import { getErrorMessage } from '../api/client'
import { usePreferences } from '../context/preferencesContext'

import type {
  DatasetSplit,
  Household,
} from '../types/energy'


export function useHouseholdSelection() {

  const { preferences } = usePreferences()

  const preferredHousehold = preferences.preferred_household

  const [split, setSplit] =
    useState<DatasetSplit>(preferences.preferred_split)

  const [households, setHouseholds] =
    useState<Household[] | null>(null)

  const [householdId, setHouseholdId] =
    useState('')

  const [dates, setDates] =
    useState<string[] | null>(null)

  const [forecastDate, setForecastDate] =
    useState('')

  const [householdError, setHouseholdError] =
    useState('')

  const [dateError, setDateError] =
    useState('')

  const [refreshKey, setRefreshKey] =
    useState(0)


  // Load available households

  useEffect(() => {
    const controller = new AbortController()

    energyApi
      .getHouseholds(split, controller.signal)
      .then(result => {
        if (controller.signal.aborted) return

        setHouseholds(result.households)

        const preferred = result.households.find(
          item => item.household_id === preferredHousehold
        )

        setHouseholdId(
          preferred?.household_id ??
          result.households[0]?.household_id ??
          ''
        )
        setHouseholdError('')
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setHouseholdError(getErrorMessage(error))
        }
      })

    return () => controller.abort()
  }, [split, refreshKey,preferredHousehold])


  // Load dates for the selected household

  useEffect(() => {
    if (!householdId) return

    const controller = new AbortController()

    energyApi
      .getAvailableDates(
        householdId,
        split,
        controller.signal
      )
      .then(result => {
        if (controller.signal.aborted) return

        setDates(result.available_dates)

        setForecastDate(
          result.available_dates[0] ?? ''
        )

        setDateError('')
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setDateError(getErrorMessage(error))
        }
      })

    return () => controller.abort()
  }, [householdId, split, refreshKey])


  function changeSplit(value: DatasetSplit) {
    if (value === split) return

    setHouseholds(null)
    setHouseholdId('')
    setDates(null)
    setForecastDate('')
    setHouseholdError('')
    setDateError('')
    setSplit(value)
  }


  function changeHousehold(value: string) {
    if (value === householdId) return

    setDates(null)
    setForecastDate('')
    setDateError('')
    setHouseholdId(value)
  }


  function retry() {
    setHouseholds(null)
    setHouseholdId('')
    setDates(null)
    setForecastDate('')
    setHouseholdError('')
    setDateError('')
    setRefreshKey(value => value + 1)
  }


  const loading =
    (households === null && !householdError) ||
    (
      Boolean(householdId) &&
      dates === null &&
      !dateError
    )

  const error = householdError || dateError

  return {
    split,
    households,
    householdId,
    dates,
    forecastDate,
    loading,
    error,
    changeSplit,
    changeHousehold,
    changeDate: setForecastDate,
    retry,
  }
}