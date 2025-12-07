import { test, expect, type Locator } from '@playwright/test'

const UI_URL = process.env.UI_URL ?? 'http://127.0.0.1:4173'
const PROMPT = 'Summarize why NEPs differ from mem0 in one sentence.'

async function waitForResponse(locator: Locator) {
  await expect(locator).not.toHaveText(/…|\.\.\./, { timeout: 180_000 })
}

test('NEP and mem0 panels respond to the same turn', async ({ page }) => {
  await page.goto(UI_URL)
  await page.getByPlaceholder('Ask something worth remembering…').fill(PROMPT)
  await page.getByRole('button', { name: /send/i }).click()

  await expect(page.getByText(`You: ${PROMPT}`, { exact: true }).first()).toBeVisible()

  const nepAssistant = page.locator('.panel').first().locator('.assistant').first()
  const memAssistant = page.locator('.panel').nth(1).locator('.assistant').first()

  await waitForResponse(nepAssistant)
  await waitForResponse(memAssistant)

  await expect(nepAssistant).toContainText('NEP:')
  await expect(memAssistant).toContainText('mem0:')
})
