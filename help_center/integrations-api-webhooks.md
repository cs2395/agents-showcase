# API and webhooks
The REST API is available on Team and Business plans. Create an API key in Settings > Developers. Rate limit: 100 requests per minute per key.
Webhooks fire on booking.created, booking.cancelled and booking.rescheduled. Failed webhook deliveries are retried 5 times over 24 hours with exponential backoff.
Webhook payloads are signed with HMAC-SHA256 using your webhook secret in the X-Lumaroo-Signature header.
