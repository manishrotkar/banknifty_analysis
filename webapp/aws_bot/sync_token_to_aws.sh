#!/usr/bin/env bash
# 1-Second Daily Morning Token Sync: PC -> AWS EC2
# Run this right after `python auth/generate_token.py` on your local PC so you generate the token ONCE, not twice!
#
# Usage:
#   AWS_KEY=~/Downloads/isoquant-mumbai.pem AWS_HOST=ubuntu@<YOUR_ELASTIC_IP> ./sync_token_to_aws.sh

set -euo pipefail

LOCAL_TOKEN="${LOCAL_TOKEN:-$HOME/trading_project/access.txt}"
LOCAL_ENV="${LOCAL_ENV:-$HOME/trading_project/.env}"
AWS_KEY="${AWS_KEY:?Set AWS_KEY=/path/to/your-key.pem}"
AWS_HOST="${AWS_HOST:?Set AWS_HOST=ubuntu@YOUR_ELASTIC_IP}"
REMOTE_DIR="${REMOTE_DIR:-~/banknifty_analysis/webapp/aws_bot/fyers_auth}"

if [[ ! -f "$LOCAL_TOKEN" ]]; then
  echo "ERROR: Local Fyers token not found at $LOCAL_TOKEN. Run 'python auth/generate_token.py' first!"
  exit 1
fi

ssh -i "$AWS_KEY" "$AWS_HOST" "mkdir -p $REMOTE_DIR"
scp -i "$AWS_KEY" "$LOCAL_TOKEN" "$AWS_HOST:$REMOTE_DIR/access.txt"
if [[ -f "$LOCAL_ENV" ]]; then
  scp -i "$AWS_KEY" "$LOCAL_ENV" "$AWS_HOST:$REMOTE_DIR/.env"
fi
echo "✅ Today's Fyers token synced to AWS ($AWS_HOST) — Strategy No.1 Paper Bot is ready for 11:00 IST!"
