import { useState } from 'react'
import AccountMenu from '../components/AccountMenu'
import PreferencesProvider from '../context/PreferencesProvider'

import {
  AppBar,
  Box,
  Chip,
  Divider,
  Drawer,
  IconButton,
  List,
  ListItemButton,
  ListItemIcon,
  ListItemText,
  Stack,
  Toolbar,
  Typography,
  useMediaQuery,
  useTheme,
} from '@mui/material'

import BoltRoundedIcon from '@mui/icons-material/BoltRounded'
import HomeRoundedIcon from '@mui/icons-material/HomeRounded'
import LocalLaundryServiceRoundedIcon from '@mui/icons-material/LocalLaundryServiceRounded'
import TipsAndUpdatesRoundedIcon from '@mui/icons-material/TipsAndUpdatesRounded'
import InsightsRoundedIcon from '@mui/icons-material/InsightsRounded'
import HistoryRoundedIcon from '@mui/icons-material/HistoryRounded'
import SettingsRoundedIcon from '@mui/icons-material/SettingsRounded'
import MenuRoundedIcon from '@mui/icons-material/MenuRounded'

import {
  NavLink,
  Outlet,
  useLocation,
} from 'react-router-dom'


// ==================================================
// 1. DASHBOARD CONFIGURATION
// ==================================================

const DRAWER_WIDTH = 260

const navigation = [
  {
    label: 'My Household',
    path: '/household',
    icon: HomeRoundedIcon,
  },
  {
    label: 'Appliance Optimisation',
    path: '/appliances',
    icon: LocalLaundryServiceRoundedIcon,
  },
  {
    label: 'Recommendations',
    path: '/recommendations',
    icon: TipsAndUpdatesRoundedIcon,
  },
  {
    label: 'Model Analytics',
    path: '/analytics',
    icon: InsightsRoundedIcon,
  },
  {
    label: 'My History',
    path: '/history',
    icon: HistoryRoundedIcon,
  },
  {
    label: 'Settings',
    path: '/settings',
    icon: SettingsRoundedIcon,
  },
]


// ==================================================
// 2. DASHBOARD LAYOUT
// ==================================================

export default function DashboardLayout() {
  const [mobileOpen, setMobileOpen] = useState(false)

  const theme = useTheme()

  const desktop = useMediaQuery(
    theme.breakpoints.up('md')
  )

  const location = useLocation()

  const currentPage = navigation.find(
    item => item.path === location.pathname
  )


  // ==================================================
  // 3. SIDEBAR
  // ==================================================

  const sidebar = (
    <Box
      sx={{
        height: '100%',
        display: 'flex',
        flexDirection: 'column',
        color: '#FFFFFF',
        bgcolor: '#102331',
      }}
    >

      {/* Application branding */}

      <Stack
        direction="row"
        spacing={1.5}
        sx={{
          alignItems: 'center',
          px: 2.5,
          py: 3,
        }}
      >
        <Box
          sx={{
            display: 'grid',
            placeItems: 'center',
            width: 42,
            height: 42,
            borderRadius: 2,
            bgcolor: '#087F5B',
          }}
        >
          <BoltRoundedIcon />
        </Box>

        <Typography
          variant="h6"
          sx={{
            fontWeight: 700,
            fontSize: '1.05rem',
          }}
        >
          SmartEnergyAI
        </Typography>

      </Stack>

      <Divider
        sx={{ borderColor: '#29404F' }}
      />


      {/* Main navigation */}

      <List
        sx={{
          px: 1.5,
          py: 2.5,
          flexGrow: 1,
        }}
      >
        {navigation.map(item => {
          const Icon = item.icon

          const selected =
            location.pathname === item.path

          return (
            <ListItemButton
              key={item.path}
              component={NavLink}
              to={item.path}
              selected={selected}
              onClick={() => setMobileOpen(false)}
              sx={{
                mb: 0.75,
                minHeight: 46,
                borderRadius: 2,
                color: '#C5D1DB',

                '&.Mui-selected': {
                  bgcolor: '#17654A',
                  color: '#FFFFFF',
                },

                '&.Mui-selected:hover': {
                  bgcolor: '#1A7556',
                },

                '&:hover': {
                  bgcolor: '#203746',
                },
              }}
            >
              <ListItemIcon
                sx={{
                  color: 'inherit',
                  minWidth: 36,
                }}
              >
                <Icon fontSize="small" />
              </ListItemIcon>

              <ListItemText
                primary={item.label}
                sx={{
                  '& .MuiListItemText-primary': {
                    fontSize: '0.875rem',
                    fontWeight: selected ? 600 : 400,
                  },
                }}
              />

            </ListItemButton>
          )
        })}
      </List>


      {/* Dataset information */}

      <Box sx={{ px: 3, py: 2.5 }}>

        <Divider
          sx={{
            mb: 2,
            borderColor: '#29404F',
          }}
        />

        <Typography
          variant="caption"
          sx={{ color: '#9DB0BD' }}
        >
          Historical energy dataset
        </Typography>

        <Typography
          variant="body2"
          sx={{
            fontWeight: 600,
            mt: 0.5,
          }}
        >
          500 selected households
        </Typography>

      </Box>

    </Box>
  )


  // ==================================================
  // 4. RESPONSIVE DASHBOARD
  // ==================================================

  return (
    <Box
      sx={{
        display: 'flex',
        minHeight: '100vh',
      }}
    >

      {/* Responsive sidebar */}

      <Drawer
        variant={desktop ? 'permanent' : 'temporary'}
        open={desktop || mobileOpen}
        onClose={() => setMobileOpen(false)}
        sx={{
          width: desktop ? DRAWER_WIDTH : 0,
          flexShrink: 0,

          '& .MuiDrawer-paper': {
            width: DRAWER_WIDTH,
            boxSizing: 'border-box',
            border: 0,
          },
        }}
      >
        {sidebar}
      </Drawer>


      {/* Main page area */}

      <Box
        component="main"
        sx={{
          flexGrow: 1,
          minWidth: 0,
        }}
      >

        {/* Top navigation bar */}

        <AppBar
          position="sticky"
          color="inherit"
          elevation={0}
          sx={{
            borderBottom: '1px solid',
            borderColor: 'divider',
          }}
        >
          <Toolbar
            sx={{
              gap: 2,
              px: { xs: 2, md: 4 },
            }}
          >

            {!desktop && (
              <IconButton
                aria-label="Open navigation"
                onClick={() => setMobileOpen(true)}
              >
                <MenuRoundedIcon />
              </IconButton>
            )}

            <Typography
              variant="h6"
              sx={{ flexGrow: 1 }}
            >
              {currentPage?.label || 'SmartEnergyAI'}
            </Typography>

            <Chip
              size="small"
              label="Historical data · 2013"
              variant="outlined"
              sx={{
                display: {
                  xs: 'none',
                  sm: 'inline-flex',
                },
              }}
            />
            <AccountMenu />
          </Toolbar>
        </AppBar>


        {/* Current route content */}

        <Box
          sx={{
            p: { xs: 2, md: 4 },
            maxWidth: 1600,
            mx: 'auto',
          }}
        >
          <PreferencesProvider>
              <Outlet />
            </PreferencesProvider>
        </Box>

      </Box>

    </Box>
  )
}