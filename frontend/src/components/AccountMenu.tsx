import { useState } from 'react'

import {
  Alert,
  Avatar,
  Button,
  Snackbar,
  Stack,
  Typography,
} from '@mui/material'

import LogoutRoundedIcon from '@mui/icons-material/LogoutRounded'

import { useAuth } from '../hooks/useAuth'
import { getErrorMessage } from '../api/client'


export default function AccountMenu() {
  const { user, logout } = useAuth()

  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')

  async function handleLogout() {
    setSubmitting(true)
    setError('')

    try {
      await logout()
    } catch (error) {
      setError(getErrorMessage(error))
    } finally {
      setSubmitting(false)
    }
  }

  if (!user) {
    return null
  }

  return (
    <>
      <Stack
        direction="row"
        spacing={1.5}
        sx={{ alignItems: 'center' }}
      >
        <Avatar
          sx={{
            width: 34,
            height: 34,
            bgcolor: 'primary.main',
            fontSize: '0.9rem',
          }}
        >
          {user.username.charAt(0).toUpperCase()}
        </Avatar>

        <Typography
          variant="body2"
          sx={{
            fontWeight: 600,
            display: {
              xs: 'none',
              md: 'block',
            },
          }}
        >
          {user.username}
        </Typography>

        <Button
          size="small"
          color="inherit"
          startIcon={<LogoutRoundedIcon />}
          disabled={submitting}
          onClick={() => void handleLogout()}
        >
          Logout
        </Button>

      </Stack>

      <Snackbar
        open={Boolean(error)}
        autoHideDuration={6000}
        onClose={() => setError('')}
      >
        <Alert
          severity="error"
          onClose={() => setError('')}
        >
          {error}
        </Alert>
      </Snackbar>
    </>
  )
}