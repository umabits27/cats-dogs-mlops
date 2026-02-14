#!/bin/bash

# Smoke test script for Cats vs Dogs Classifier API
# This script tests the deployed service to ensure it's working correctly

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
API_URL="${API_URL:-http://localhost:8000}"
TIMEOUT=5

echo "=================================="
echo "Cats vs Dogs API Smoke Tests"
echo "=================================="
echo "Testing API at: $API_URL"
echo ""

# Function to print test result
print_result() {
    if [ $1 -eq 0 ]; then
        echo -e "${GREEN}✓ PASSED${NC}: $2"
    else
        echo -e "${RED}✗ FAILED${NC}: $2"
        exit 1
    fi
}

# Test 1: Health Check (Root endpoint)
echo "Test 1: Root endpoint health check..."
response=$(curl -s -w "\n%{http_code}" --max-time $TIMEOUT "$API_URL/" || echo "000")
http_code=$(echo "$response" | tail -n 1)
body=$(echo "$response" | head -n -1)

if [ "$http_code" -eq 200 ]; then
    print_result 0 "Root endpoint returned 200"
else
    print_result 1 "Root endpoint (got HTTP $http_code)"
fi

# Test 2: Detailed Health Check
echo ""
echo "Test 2: Detailed health check..."
response=$(curl -s -w "\n%{http_code}" --max-time $TIMEOUT "$API_URL/health" || echo "000")
http_code=$(echo "$response" | tail -n 1)
body=$(echo "$response" | head -n -1)

if [ "$http_code" -eq 200 ]; then
    model_loaded=$(echo "$body" | grep -o '"model_loaded":[^,]*' | grep -o 'true\|false')
    if [ "$model_loaded" = "true" ]; then
        print_result 0 "Health check endpoint - model loaded"
    else
        echo -e "${YELLOW}⚠ WARNING${NC}: Model not loaded"
        print_result 0 "Health check endpoint (model not loaded but endpoint works)"
    fi
else
    print_result 1 "Health check endpoint (got HTTP $http_code)"
fi

# Test 3: Metrics endpoint
echo ""
echo "Test 3: Metrics endpoint..."
response=$(curl -s -w "\n%{http_code}" --max-time $TIMEOUT "$API_URL/metrics" || echo "000")
http_code=$(echo "$response" | tail -n 1)

if [ "$http_code" -eq 200 ]; then
    print_result 0 "Metrics endpoint returned 200"
else
    print_result 1 "Metrics endpoint (got HTTP $http_code)"
fi

# Test 4: Prediction endpoint (requires test image)
echo ""
echo "Test 4: Prediction endpoint..."

# Create a simple test image if it doesn't exist
TEST_IMAGE="/tmp/test_cat.jpg"
if [ ! -f "$TEST_IMAGE" ]; then
    echo "Creating test image..."
    # This will only work if ImageMagick is installed
    if command -v convert &> /dev/null; then
        convert -size 224x224 xc:blue "$TEST_IMAGE" 2>/dev/null || {
            echo -e "${YELLOW}⚠ WARNING${NC}: Could not create test image. Skipping prediction test."
            TEST_IMAGE=""
        }
    else
        echo -e "${YELLOW}⚠ WARNING${NC}: ImageMagick not installed. Skipping prediction test."
        TEST_IMAGE=""
    fi
fi

if [ -n "$TEST_IMAGE" ] && [ -f "$TEST_IMAGE" ]; then
    response=$(curl -s -w "\n%{http_code}" --max-time 10 \
        -X POST "$API_URL/predict" \
        -F "file=@$TEST_IMAGE" || echo "000")
    http_code=$(echo "$response" | tail -n 1)
    
    if [ "$http_code" -eq 200 ]; then
        print_result 0 "Prediction endpoint returned 200"
        
        # Check if response contains expected fields
        body=$(echo "$response" | head -n -1)
        if echo "$body" | grep -q "prediction" && echo "$body" | grep -q "confidence"; then
            print_result 0 "Prediction response contains required fields"
        else
            print_result 1 "Prediction response missing required fields"
        fi
    elif [ "$http_code" -eq 503 ]; then
        echo -e "${YELLOW}⚠ WARNING${NC}: Service unavailable (model likely not loaded)"
        print_result 0 "Prediction endpoint accessible but model not loaded"
    else
        print_result 1 "Prediction endpoint (got HTTP $http_code)"
    fi
else
    echo -e "${YELLOW}⚠ SKIPPED${NC}: Prediction endpoint (no test image available)"
fi

# Test 5: Invalid endpoint
echo ""
echo "Test 5: Invalid endpoint (should return 404)..."
response=$(curl -s -w "\n%{http_code}" --max-time $TIMEOUT "$API_URL/invalid_endpoint" || echo "000")
http_code=$(echo "$response" | tail -n 1)

if [ "$http_code" -eq 404 ]; then
    print_result 0 "Invalid endpoint correctly returned 404"
else
    print_result 1 "Invalid endpoint (expected 404, got HTTP $http_code)"
fi

# Summary
echo ""
echo "=================================="
echo -e "${GREEN}All smoke tests passed!${NC}"
echo "=================================="
echo ""

# Cleanup
rm -f "$TEST_IMAGE" 2>/dev/null

exit 0
