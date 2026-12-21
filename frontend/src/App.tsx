import {
  Navigate,
  Route,
  Routes,
} from 'react-router-dom'

import HouseholdPage from './pages/household/HouseholdPage'
import DashboardLayout from './layouts/DashboardLayout'
import ProtectedRoute from './components/ProtectedRoute'
import AuthPage from './pages/auth/AuthPage'
import AppliancePage from './pages/appliances/AppliancePage'
import RecommendationPage from './pages/recommendations/RecommendationPage'
import AnalyticsPage from './pages/analytics/AnalyticsPage'
import HistoryPage from './pages/history/HistoryPage'
import SettingsPage from './pages/settings/SettingsPage'

export default function App() {
  return (
    <Routes>

      {/* Public authentication routes */}

      <Route
        path="/login"
        element={
          <AuthPage key="login" mode="login" />
        }
      />

      <Route
        path="/register"
        element={
          <AuthPage key="register" mode="register" />
        }
      />


      {/* Protected application routes */}

      <Route element={<ProtectedRoute />}>

        <Route element={<DashboardLayout />}>

          <Route
            index
            element={
              <Navigate to="/household" replace />
            }
          />
            <Route
              path="/household"
              element={<HouseholdPage />}
            />

          <Route
              path="/appliances"
              element={<AppliancePage />}
            />

            <Route
              path="/recommendations"
              element={<RecommendationPage />}
            />

          <Route path="/analytics" element={<AnalyticsPage />} />

          <Route path="/history" element={<HistoryPage />} />
            <Route path="/settings" element={<SettingsPage />} />

        </Route>

      </Route>


      {/* Unknown routes */}

      <Route
        path="*"
        element={
          <Navigate to="/household" replace />
        }
      />

    </Routes>
  )
}