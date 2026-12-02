# Failed payments
If a card payment fails, we retry 3 times over 7 days and email the billing contact each time.
After the third failed retry the workspace moves to read-only mode: existing bookings still happen and reminders still send, but nobody can create new booking pages or edit availability.
Updating the card in Settings > Billing > Payment method retries the charge immediately and restores full access within a few minutes.
