import type {
  ApplianceDraft,
  ApplianceParameters,
} from '../types/energy'


export const DEFAULT_APPLIANCE: ApplianceDraft = {
  appliance_name: 'Washing Machine',
  energy_kwh: '1.0',
  duration_intervals: 2,
  original_start: 10,
  earliest_start: 0,
  latest_finish: 48,
}


// Convert a half-hour interval index to GMT time.

export function intervalToTime(interval: number): string {
  const hour = Math.floor(interval / 2)
  const minute = (interval % 2) * 30

  return (
    String(hour).padStart(2, '0') +
    ':' +
    String(minute).padStart(2, '0')
  )
}


// Validate appliance form values before calling Django.

export function validateAppliance(
  draft: ApplianceDraft
): ApplianceParameters {
  const name = draft.appliance_name.trim()
  const energy = Number(draft.energy_kwh)

  if (!name || name.length > 100) {
    throw new Error(
      'Enter a valid appliance name of up to 100 characters.'
    )
  }

  if (!Number.isFinite(energy) || energy <= 0) {
    throw new Error(
      'Appliance energy must be greater than zero.'
    )
  }

  const {
    duration_intervals,
    original_start,
    earliest_start,
    latest_finish,
  } = draft

  if (
    ![
      duration_intervals,
      original_start,
      earliest_start,
      latest_finish,
    ].every(Number.isInteger)
  ) {
    throw new Error(
      'Scheduling values must use half-hour intervals.'
    )
  }

  if (duration_intervals < 1 || duration_intervals > 48) {
    throw new Error(
      'The cycle must last between 30 minutes and 24 hours.'
    )
  }

  if (
    earliest_start < 0 ||
    latest_finish > 48 ||
    earliest_start >= latest_finish
  ) {
    throw new Error(
      'Invalid permitted operating hours.'
    )
  }

  if (
    earliest_start + duration_intervals > latest_finish
  ) {
    throw new Error(
      'The appliance cycle cannot fit within permitted hours.'
    )
  }

  if (
    original_start < earliest_start ||
    original_start >= 48 ||
    original_start + duration_intervals > latest_finish
  ) {
    throw new Error(
      'The original appliance cycle must fit within permitted hours.'
    )
  }

  return {
    ...draft,
    appliance_name: name,
    energy_kwh: energy,
  }
}