"""
Extract Reasoning Tags from Consumer Feedback using Claude LLM

This script reads consumer feedback data from a Unity Catalog table
and uses Claude to extract reasoning tags and insights from the feedback text.
"""

from openai import OpenAI
import os
import json
import time
from typing import List, Dict
from utils import read_databricks_config, get_llm_model_name, get_env_variable
import requests


def read_table_data(workspace_url: str, api_token: str, table_name: str, limit: int = 10) -> List[Dict]:
    """
    Read data from a Unity Catalog table using SQL query.

    Args:
        workspace_url: Your Databricks workspace URL
        api_token: Your Databricks API token
        table_name: Full table name (catalog.schema.table)
        limit: Number of rows to read

    Returns:
        List of dictionaries representing table rows
    """
    endpoint = f"{workspace_url}/api/2.0/sql/statements"

    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json"
    }

    query = f"SELECT * FROM {table_name} LIMIT {limit}"

    payload = {
        "statement": query,
        "warehouse_id": None,  # Uses default warehouse
        "disposition": "INLINE"
    }

    try:
        response = requests.post(endpoint, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()

        if "result" in result and "data_array" in result["result"]:
            columns = result["result"]["column_name"]
            data = []
            for row in result["result"]["data_array"]:
                data.append(dict(zip(columns, row)))
            return data
        return []

    except Exception as e:
        print(f"Error reading table: {e}")
        return []


def extract_feedback_tags(feedback_text: str, client: OpenAI, model_name: str) -> Dict:
    """
    Extract reasoning tags and insights from consumer feedback using Claude LLM.

    Args:
        feedback_text: The consumer feedback text to analyze
        client: OpenAI client configured for Databricks
        model_name: The LLM model endpoint name

    Returns:
        Dictionary containing extracted tags and analysis
    """

    prompt = f"""Analyze the following consumer feedback and extract reasoning tags. 
    
Feedback: "{feedback_text}"

Please provide:
1. **Main Sentiment**: positive, negative, neutral, or mixed
2. **Topic Tags**: List of 2-4 main topics (e.g., quality, price, delivery, customer service)
3. **Issues Identified**: Any specific problems or complaints mentioned
4. **Praise Points**: Any positive aspects mentioned
5. **Actionable Insights**: 1-2 recommendations based on the feedback
6. **Priority Level**: high, medium, or low based on urgency

Format your response as JSON."""

    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": "You are a customer feedback analyst specializing in extracting structured insights and tags from consumer reviews and feedback. Always respond with valid JSON."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        model=model_name,
        max_tokens=512
    )

    response_text = chat_completion.choices[0].message.content

    try:
        # Try to parse JSON from the response
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}') + 1
        if start_idx != -1 and end_idx > start_idx:
            json_str = response_text[start_idx:end_idx]
            return json.loads(json_str)
    except json.JSONDecodeError:
        pass

    return {"raw_response": response_text}


def process_feedback_data(feedback_list: List[str], client: OpenAI, model_name: str) -> List[Dict]:
    """
    Process multiple feedback texts and extract tags for each.

    Args:
        feedback_list: List of feedback texts
        client: OpenAI client configured for Databricks
        model_name: The LLM model endpoint name

    Returns:
        List of extracted tags and analysis for each feedback
    """
    results = []

    for idx, feedback in enumerate(feedback_list, 1):
        print(f"\n⏳ Processing feedback {idx}/{len(feedback_list)}...")
        print(f"   Text: {feedback[:80]}...")

        tags = extract_feedback_tags(feedback, client, model_name)
        results.append({
            "feedback_index": idx,
            "original_feedback": feedback,
            "extracted_tags": tags
        })

        # Rate limiting - wait a bit between requests
        if idx < len(feedback_list):
            time.sleep(1)

    return results


def main():
    """Main execution function"""

    # Get Databricks configuration from environment variables
    profile = get_env_variable("DATABRICKS_PROFILE", default="DEFAULT")
    workspace_url, databricks_token = read_databricks_config(profile)
    model_name = get_llm_model_name()

    # Initialize OpenAI client for Databricks
    client = OpenAI(
        api_key=databricks_token,
        base_url=f"{workspace_url}/serving-endpoints"
    )

    print("=" * 100)
    print("CONSUMER FEEDBACK TAG EXTRACTION USING CLAUDE LLM")
    print("=" * 100)

    # Sample consumer feedback data (you can replace this with actual table data)
    sample_feedback = [
        "The product quality is excellent but the shipping took way too long. I ordered it 3 weeks ago and it just arrived today.",
        "Terrible customer service! Called 5 times and no one answered. The product itself is fine though.",
        "Amazing experience overall! Fast shipping, great packaging, and the product exceeded my expectations.",
        "The price is too high compared to competitors. Quality is okay but not worth the cost.",
        "Good value for money. A few minor defects but customer support was very helpful in resolving them.",
    ]

    print("\n📋 Sample Consumer Feedback:")
    for idx, feedback in enumerate(sample_feedback, 1):
        print(f"\n{idx}. {feedback}")

    # Process feedback and extract tags
    print("\n" + "=" * 100)
    print("EXTRACTING TAGS FROM FEEDBACK...")
    print("=" * 100)

    results = process_feedback_data(sample_feedback, client, model_name)

    # Display results
    print("\n" + "=" * 100)
    print("EXTRACTION RESULTS")
    print("=" * 100)

    for result in results:
        print(f"\n{'='*80}")
        print(f"Feedback #{result['feedback_index']}")
        print(f"{'='*80}")
        print(f"Original: {result['original_feedback']}")
        print(f"\nExtracted Tags:")
        print(json.dumps(result['extracted_tags'], indent=2))

    # Summary statistics
    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)

    sentiment_count = {}
    all_topics = {}

    for result in results:
        tags = result['extracted_tags']

        # Try different key variations for sentiment
        sentiment = None
        for key in ['main_sentiment', 'Main Sentiment', 'sentiment']:
            if key in tags:
                sentiment = tags[key]
                break

        if sentiment:
            sentiment_count[sentiment] = sentiment_count.get(sentiment, 0) + 1

        # Try different key variations for topics
        topics = None
        for key in ['topic_tags', 'Topic Tags', 'topics']:
            if key in tags:
                topics = tags[key]
                break

        if topics:
            if isinstance(topics, list):
                for topic in topics:
                    all_topics[topic] = all_topics.get(topic, 0) + 1

    print(f"\nTotal Feedback Processed: {len(results)}")
    print(f"\nSentiment Distribution:")
    for sentiment, count in sentiment_count.items():
        print(f"  - {sentiment}: {count}")

    print(f"\nMost Common Topics:")
    for topic, count in sorted(all_topics.items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"  - {topic}: {count} mentions")


if __name__ == "__main__":
    main()

