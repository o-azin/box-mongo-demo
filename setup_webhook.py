"""
setup_webhook.py
────────────────
One-time script: registers a Box webhook on a folder so that every time
a file is uploaded, Box POSTs to your server's /webhook endpoint.

Run once after starting your server and exposing it with ngrok:

  python setup_webhook.py

Copy the printed primary_key into your .env as BOX_WEBHOOK_PRIMARY_KEY.
"""

import os
from dotenv import load_dotenv
from box_sdk_gen import (
    BoxClient,
    BoxCCGAuth,
    CCGConfig,
    CreateWebhookTargetTypeField,
    CreateWebhookTarget,
    CreateWebhookTriggers,
)

load_dotenv(override=True)  # .env wins over stale shell exports

# ── Config ────────────────────────────────────────────────────────────────────
WEBHOOK_URL = os.environ.get("WEBHOOK_URL")          # e.g. https://xxxx.ngrok.io/webhook
FOLDER_ID   = os.environ.get("BOX_FOLDER_ID", "0")  # "0" = root; paste your folder ID


def main():
    if not WEBHOOK_URL:
        raise SystemExit(
            "❌  Set WEBHOOK_URL in your .env (e.g. https://xxxx.ngrok-free.app/webhook)"
        )

    config = CCGConfig(
        client_id=os.environ["BOX_CLIENT_ID"],
        client_secret=os.environ["BOX_CLIENT_SECRET"],
        enterprise_id=os.environ["BOX_ENTERPRISE_ID"],
    )
    client = BoxClient(auth=BoxCCGAuth(config=config))

    webhook = client.webhooks.create_webhook(
        target=CreateWebhookTarget(
            id=FOLDER_ID,
            type=CreateWebhookTargetTypeField.FOLDER,
        ),
        address=WEBHOOK_URL,
        triggers=[CreateWebhookTriggers.FILE_UPLOADED],
    )

    print("\n✅  Webhook registered!")
    print(f"   Webhook ID    : {webhook.id}")
    print(f"   Watching folder: {FOLDER_ID}")
    print(f"   Posting to     : {WEBHOOK_URL}")
    print(f"\n   Primary Key  → {webhook.primary_key}")
    print(f"   Secondary Key→ {webhook.secondary_key}")
    print("\n👉  Copy the Primary Key into your .env as BOX_WEBHOOK_PRIMARY_KEY, then restart the server.")


if __name__ == "__main__":
    main()
