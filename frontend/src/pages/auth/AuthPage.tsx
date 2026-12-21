import { useState } from 'react'
import type { FormEvent } from 'react'

import {
  Alert,
  Avatar,
  Box,
  Button,
  CircularProgress,
  Link,
  Paper,
  Stack,
  TextField,
  Typography,
} from '@mui/material'

import BoltRoundedIcon from '@mui/icons-material/BoltRounded'

import {
  Link as RouterLink,
  Navigate,
  useNavigate,
} from 'react-router-dom'

import { useAuth } from '../../hooks/useAuth'
import { getErrorMessage } from '../../api/client'

interface AuthPageProps {
  mode?: 'login' | 'register'
}

export default function AuthPage({
  mode = 'login',
}: AuthPageProps) {
  const navigate = useNavigate()

  const { user, loading, login, register } = useAuth()

  const isRegister = mode === 'register'

  const [username, setUsername] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')

  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')

  async function handleSubmit(
    event: FormEvent<HTMLFormElement>
  ) {
    event.preventDefault()

    setError('')

    if (isRegister && password !== confirmPassword) {
      setError('Passwords do not match.')
      return
    }

    setSubmitting(true)

    try {
      if (isRegister) {
        await register({
          username: username.trim(),
          email: email.trim(),
          password,
        })

        navigate('/login', { replace: true })
      } else {
        await login({
          username: username.trim(),
          password,
        })

        navigate('/household', { replace: true })
      }
    } catch (error) {
      setError(getErrorMessage(error))
    } finally {
      setSubmitting(false)
    }
  }

  if (loading) {
    return (
      <Box
        sx={{
          minHeight: '100vh',
          display: 'grid',
          placeItems: 'center',
        }}
      >
        <CircularProgress />
      </Box>
    )
  }

  if (user) {
    return <Navigate to="/household" replace />
  }

  return (
    <Box
      sx={{
        minHeight: '100vh',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        bgcolor: 'background.default',
        p: 3,
      }}
    >
      <Paper
        elevation={0}
        sx={{
          width: '100%',
          maxWidth: 440,
          border: 1,
          borderColor: 'divider',
          borderRadius: 4,
          p: { xs: 3, sm: 4 },
        }}
      >
        <Stack spacing={3}>
          <Stack sx={{ alignItems: 'center' }} spacing={1.5}>
            <Avatar
              sx={{
                bgcolor: 'primary.main',
                width: 56,
                height: 56,
              }}
            >
              <BoltRoundedIcon fontSize="large" />
            </Avatar>

            <Typography variant="h5" sx={{ fontWeight: 700 }}>
              SmartEnergyAI
            </Typography>

            <Typography
              variant="body2"
              color="text.secondary"
              sx={{ textAlign: 'center' }}
            >
              Intelligent household energy management
            </Typography>
          </Stack>

          <Typography variant="h6" sx={{ fontWeight: 600 }}>
            {isRegister ? 'Create your account' : 'Welcome back'}
          </Typography>

          {error && (
            <Alert severity="error">
              {error}
            </Alert>
          )}

          <Box
            component="form"
            onSubmit={handleSubmit}
          >
            <Stack spacing={2}>
              <TextField
                label="Username"
                value={username}
                onChange={(event) =>
                  setUsername(event.target.value)
                }
                autoComplete="username"
                required
                fullWidth
                disabled={submitting}
              />

              {isRegister && (
                <TextField
                  label="Email address"
                  type="email"
                  value={email}
                  onChange={(event) =>
                    setEmail(event.target.value)
                  }
                  autoComplete="email"
                  required
                  fullWidth
                  disabled={submitting}
                />
              )}

              <TextField
                label="Password"
                type="password"
                value={password}
                onChange={(event) =>
                  setPassword(event.target.value)
                }
                autoComplete={
                  isRegister
                    ? 'new-password'
                    : 'current-password'
                }
                required
                fullWidth
                disabled={submitting}
              />

              {isRegister && (
                <TextField
                  label="Confirm password"
                  type="password"
                  value={confirmPassword}
                  onChange={(event) =>
                    setConfirmPassword(event.target.value)
                  }
                  autoComplete="new-password"
                  required
                  fullWidth
                  disabled={submitting}
                />
              )}

              <Button
                type="submit"
                variant="contained"
                size="large"
                fullWidth
                disabled={submitting}
              >
                {submitting
                  ? 'Please wait...'
                  : isRegister
                    ? 'Create account'
                    : 'Sign in'}
              </Button>
            </Stack>
          </Box>

          <Typography
            variant="body2"
            sx={{ textAlign: 'center' }}
            color="text.secondary"
          >
            {isRegister
              ? 'Already have an account? '
              : 'New to SmartEnergyAI? '}

            <Link
              component={RouterLink}
              to={isRegister ? '/login' : '/register'}
              underline="hover"
              sx={{ fontWeight: 600 }}
            >
              {isRegister ? 'Sign in' : 'Register'}
            </Link>
          </Typography>
        </Stack>
      </Paper>
    </Box>
  )
}