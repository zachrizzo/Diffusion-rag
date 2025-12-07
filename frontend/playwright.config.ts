import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './tests',
  timeout: 180_000,
  use: {
    baseURL: process.env.UI_URL ?? 'http://127.0.0.1:4173',
    headless: true,
  },
})
