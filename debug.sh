#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}==> Starting Python detection service...${NC}"
docker compose up -d --build

echo -e "${GREEN}==> Waiting for service to be healthy...${NC}"
for i in {1..60}; do
  if curl -s http://localhost:5001/api/health > /dev/null 2>&1; then
    echo "    Detection service is ready!"
    break
  fi
  echo "    Waiting for detection service... ($i/60)"
  sleep 2
done

echo ""
echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}  Setup complete!${NC}"
echo -e "${GREEN}============================================${NC}"
echo ""
echo "  Detection API: http://localhost:5001"
echo "  Health Check:  http://localhost:5001/api/health"
echo ""
echo -e "${YELLOW}  To start the frontend:${NC}"
echo "    cd apps/frontend && bun run dev"
echo ""
echo -e "${YELLOW}  To stop services:${NC}"
echo "    docker compose down"
echo ""
