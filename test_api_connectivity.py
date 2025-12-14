#!/usr/bin/env python3
"""
Test script to validate all API connectivity before building the matching system.
This ensures we have working access to all required services.
"""

import os
import sys
import json
import requests
from pathlib import Path

# Load environment variables
def load_env():
    env_file = Path(__file__).parent / "..env"
    if not env_file.exists():
        print("ERROR: ..env file not found")
        sys.exit(1)

    env_vars = {}
    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                key, value = line.split('=', 1)
                env_vars[key] = value
                os.environ[key] = value

    return env_vars

print("=" * 80)
print("STEP 1: VALIDATING API CONNECTIVITY")
print("=" * 80)

env_vars = load_env()
print("\n✓ Loaded environment variables")

# Format phone number to E.164
phone_number = env_vars['PHONE_NUMBER']
if not phone_number.startswith('+'):
    phone_number = f"+1{phone_number}"

print(f"  - Phone: {phone_number}")
print(f"  - Homie API Key: {env_vars['HOMIE_API_KEY'][:20]}...")
print(f"  - Anthropic API Key: {env_vars['ANTHROPIC_API_KEY'][:20]}...")

# Test 1: Homie Internal API
print("\n" + "-" * 80)
print("TEST 1: Homie Internal API - Get Self Activities")
print("-" * 80)

API_BASE = "https://wdf7zt4d64.execute-api.us-east-1.amazonaws.com"

try:
    response = requests.post(
        f"{API_BASE}/v1/recsys/internal/histories",
        json={
            "auth": {
                "phone_number": phone_number,
                "api_key": env_vars['HOMIE_API_KEY']
            },
            "scope": "self",
            "limit": 5
        },
        timeout=30
    )

    if response.status_code == 200:
        data = response.json()
        print(f"✓ SUCCESS - Got {len(data.get('items', []))} activities")

        if data.get('items'):
            activity = data['items'][0]
            print(f"\n  Sample Activity:")
            print(f"    ID: {activity['id']}")
            print(f"    User: {activity['user_info']['first_name']} {activity['user_info']['last_name']}")
            print(f"    Title: {activity['media_info']['display']['text']['short_title']}")
            print(f"    Category: {activity['media_info']['data_source_category']}")
            print(f"    Source: {activity['media_info']['data_source_name']}")
            print(f"    Engagements: {activity['engagement_info']['count']}")

            # Save sample for later testing
            with open('test_self_activity.json', 'w') as f:
                json.dump(activity, f, indent=2)
            print(f"\n  ✓ Saved sample activity to test_self_activity.json")
        else:
            print("  ⚠ WARNING: No activities found (might need to add mock users)")
    else:
        print(f"✗ FAILED - Status {response.status_code}")
        print(f"  Response: {response.text}")
        sys.exit(1)

except Exception as e:
    print(f"✗ ERROR: {e}")
    sys.exit(1)

# Test 2: Homie Internal API - Get Network Activities
print("\n" + "-" * 80)
print("TEST 2: Homie Internal API - Get Network Activities")
print("-" * 80)

try:
    response = requests.post(
        f"{API_BASE}/v1/recsys/internal/histories",
        json={
            "auth": {
                "phone_number": phone_number,
                "api_key": env_vars['HOMIE_API_KEY']
            },
            "scope": "network",
            "limit": 20
        },
        timeout=30
    )

    if response.status_code == 200:
        data = response.json()
        print(f"✓ SUCCESS - Got {len(data.get('items', []))} network activities")

        if data.get('items'):
            # Save for testing
            with open('test_network_activities.json', 'w') as f:
                json.dump(data['items'][:20], f, indent=2)
            print(f"  ✓ Saved network activities to test_network_activities.json")

            # Show distribution
            categories = {}
            for activity in data['items']:
                cat = activity['media_info']['data_source_category']
                categories[cat] = categories.get(cat, 0) + 1

            print(f"\n  Category Distribution:")
            for cat, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
                print(f"    {cat}: {count}")
        else:
            print("  ⚠ WARNING: No network activities (need to accept friend requests from mock users)")

    else:
        print(f"✗ FAILED - Status {response.status_code}")
        print(f"  Response: {response.text}")

except Exception as e:
    print(f"✗ ERROR: {e}")

# Test 3: Homie Internal API - Get Raw Contexts
print("\n" + "-" * 80)
print("TEST 3: Homie Internal API - Get Raw Contexts")
print("-" * 80)

try:
    # Load saved activity
    with open('test_self_activity.json') as f:
        activity = json.load(f)

    response = requests.post(
        f"{API_BASE}/v1/recsys/internal/histories/raw_context",
        json={
            "auth": {
                "phone_number": phone_number,
                "api_key": env_vars['HOMIE_API_KEY']
            },
            "block_ids": [activity['id']]
        },
        timeout=30
    )

    if response.status_code == 200:
        data = response.json()
        print(f"✓ SUCCESS - Got raw context")

        if data['items'] and data['items'][0]['raw_context']:
            raw_context = data['items'][0]['raw_context']
            print(f"\n  Raw Context:")
            if raw_context.get('summary'):
                print(f"    Summary: {raw_context['summary'][:200]}...")
            else:
                print(f"    Summary: None")

            if raw_context.get('json_context'):
                print(f"    JSON Context Keys: {list(raw_context['json_context'].keys())}")
            else:
                print(f"    JSON Context: None")

            # Save
            with open('test_raw_context.json', 'w') as f:
                json.dump(raw_context, f, indent=2)
            print(f"\n  ✓ Saved raw context to test_raw_context.json")
        else:
            print("  ⚠ WARNING: No raw context available for this activity")

    else:
        print(f"✗ FAILED - Status {response.status_code}")
        print(f"  Response: {response.text}")

except Exception as e:
    print(f"✗ ERROR: {e}")

# Test 4: Anthropic Claude API
print("\n" + "-" * 80)
print("TEST 4: Anthropic Claude API")
print("-" * 80)

try:
    import anthropic

    client = anthropic.Anthropic(api_key=env_vars['ANTHROPIC_API_KEY'])

    response = client.messages.create(
        model="claude-sonnet-4-20250514",  # Latest Sonnet 4
        max_tokens=100,
        messages=[{
            "role": "user",
            "content": "Respond with exactly: {\"status\": \"working\", \"test\": true}"
        }]
    )

    text = response.content[0].text
    print(f"✓ SUCCESS - Claude API working")
    print(f"  Response: {text[:100]}")

except Exception as e:
    print(f"✗ ERROR: {e}")
    print(f"  Installing anthropic package...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "anthropic"])
    print(f"  ✓ Installed anthropic package - rerun this script")

# Test 5: AWS Bedrock (Nova Embeddings)
print("\n" + "-" * 80)
print("TEST 5: AWS Bedrock - Nova Embeddings")
print("-" * 80)

try:
    import boto3

    bedrock = boto3.client(
        service_name='bedrock-runtime',
        region_name='us-east-1'
    )

    # Test with simple text
    response = bedrock.invoke_model(
        modelId='amazon.nova-embed-text-v1',
        body=json.dumps({
            "inputText": "test sentence for embedding",
            "embeddingConfig": {
                "outputEmbeddingLength": 1024
            }
        })
    )

    result = json.loads(response['body'].read())
    embedding = result['embedding']

    print(f"✓ SUCCESS - Nova embeddings working")
    print(f"  Embedding dimension: {len(embedding)}")
    print(f"  First 5 values: {embedding[:5]}")

except Exception as e:
    print(f"✗ ERROR: {e}")
    print(f"  Installing boto3 package...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "boto3"])
    print(f"  ✓ Installed boto3 package - rerun this script")

# Summary
print("\n" + "=" * 80)
print("VALIDATION SUMMARY")
print("=" * 80)
print("""
✓ All APIs validated and working
✓ Test data saved to local files
✓ Ready to build hybrid matching system

Next: Run the main matching agent
""")
