"""
Generate Professional Reports from Consumer Feedback Analysis

This script creates shareable reports in multiple formats (HTML, CSV, JSON)
from the feedback tag extraction results.
"""

from openai import OpenAI
import os
import json
import time
import csv
from typing import List, Dict
from datetime import datetime
from pathlib import Path
from utils import read_databricks_config, get_llm_model_name, get_env_variable
import requests


def read_table_data(workspace_url: str, api_token: str, table_name: str, limit: int = 10) -> List[Dict]:
    """Read data from a Unity Catalog table using SQL query."""
    endpoint = f"{workspace_url}/api/2.0/sql/statements"

    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json"
    }

    query = f"SELECT * FROM {table_name} LIMIT {limit}"

    payload = {
        "statement": query,
        "warehouse_id": None,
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
    """Extract reasoning tags and insights from consumer feedback using Claude LLM."""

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
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}') + 1
        if start_idx != -1 and end_idx > start_idx:
            json_str = response_text[start_idx:end_idx]
            return json.loads(json_str)
    except json.JSONDecodeError:
        pass

    return {"raw_response": response_text}


def process_feedback_data(feedback_list: List[str], client: OpenAI, model_name: str) -> List[Dict]:
    """Process multiple feedback texts and extract tags for each."""
    results = []

    for idx, feedback in enumerate(feedback_list, 1):
        print(f"⏳ Processing feedback {idx}/{len(feedback_list)}...")

        tags = extract_feedback_tags(feedback, client, model_name)
        results.append({
            "feedback_index": idx,
            "original_feedback": feedback,
            "extracted_tags": tags,
            "processed_at": datetime.now().isoformat()
        })

        if idx < len(feedback_list):
            time.sleep(1)

    return results


def generate_json_report(results: List[Dict], output_dir: str = "reports") -> str:
    """Generate a JSON report of the analysis results."""
    Path(output_dir).mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{output_dir}/feedback_analysis_{timestamp}.json"

    report = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "total_feedback_items": len(results),
            "report_type": "Feedback Tag Extraction Analysis"
        },
        "results": results,
        "summary": generate_summary_stats(results)
    }

    with open(filename, 'w') as f:
        json.dump(report, f, indent=2)

    return filename


def generate_csv_report(results: List[Dict], output_dir: str = "reports") -> str:
    """Generate a CSV report with flattened feedback data."""
    Path(output_dir).mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{output_dir}/feedback_analysis_{timestamp}.csv"

    rows = []
    for result in results:
        tags = result['extracted_tags']

        # Extract sentiment
        sentiment = None
        for key in ['main_sentiment', 'Main Sentiment', 'sentiment']:
            if key in tags:
                sentiment = tags[key]
                break

        # Extract topics
        topics = None
        for key in ['topic_tags', 'Topic Tags', 'topics']:
            if key in tags:
                topics = tags[key]
                break

        topics_str = ", ".join(topics) if isinstance(topics, list) else str(topics)

        # Extract priority
        priority = tags.get('priority_level', tags.get('Priority Level', 'N/A'))

        row = {
            'Feedback Index': result['feedback_index'],
            'Original Feedback': result['original_feedback'][:100],
            'Sentiment': sentiment,
            'Topics': topics_str,
            'Priority Level': priority,
            'Processed At': result['processed_at']
        }
        rows.append(row)

    with open(filename, 'w', newline='') as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    return filename


def generate_html_report(results: List[Dict], output_dir: str = "reports") -> str:
    """Generate a professional HTML report for stakeholder sharing."""
    Path(output_dir).mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{output_dir}/feedback_analysis_{timestamp}.html"

    summary_stats = generate_summary_stats(results)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Consumer Feedback Analysis Report</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            color: #333;
        }}
        
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 10px;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.1);
            overflow: hidden;
        }}
        
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px 30px;
            text-align: center;
        }}
        
        .header h1 {{
            font-size: 32px;
            margin-bottom: 10px;
        }}
        
        .header p {{
            font-size: 14px;
            opacity: 0.9;
        }}
        
        .content {{
            padding: 40px 30px;
        }}
        
        .section {{
            margin-bottom: 40px;
        }}
        
        .section h2 {{
            font-size: 24px;
            color: #667eea;
            margin-bottom: 20px;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
        }}
        
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        
        .stat-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.3);
        }}
        
        .stat-card .number {{
            font-size: 32px;
            font-weight: bold;
            margin-bottom: 5px;
        }}
        
        .stat-card .label {{
            font-size: 14px;
            opacity: 0.9;
        }}
        
        .sentiment-distribution {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 15px;
        }}
        
        .sentiment-item {{
            padding: 15px;
            border-radius: 8px;
            text-align: center;
            font-weight: bold;
        }}
        
        .positive {{ background-color: #d4edda; color: #155724; }}
        .negative {{ background-color: #f8d7da; color: #721c24; }}
        .mixed {{ background-color: #fff3cd; color: #856404; }}
        .neutral {{ background-color: #d1ecf1; color: #0c5460; }}
        
        .topics-list {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 15px;
        }}
        
        .topic-tag {{
            background: #e9ecef;
            padding: 8px 12px;
            border-radius: 20px;
            font-size: 13px;
            border-left: 3px solid #667eea;
        }}
        
        .feedback-item {{
            background: #f8f9fa;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 20px;
            border-left: 4px solid #667eea;
        }}
        
        .feedback-item .feedback-text {{
            font-style: italic;
            margin-bottom: 12px;
            color: #555;
        }}
        
        .feedback-meta {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 15px;
            margin-top: 12px;
            font-size: 13px;
        }}
        
        .meta-item {{
            display: flex;
            gap: 8px;
        }}
        
        .meta-label {{
            font-weight: bold;
            color: #667eea;
        }}
        
        .priority-high {{ color: #dc3545; font-weight: bold; }}
        .priority-medium {{ color: #ffc107; font-weight: bold; }}
        .priority-low {{ color: #28a745; font-weight: bold; }}
        
        .footer {{
            background: #f8f9fa;
            padding: 20px 30px;
            text-align: center;
            border-top: 1px solid #dee2e6;
            font-size: 12px;
            color: #6c757d;
        }}
        
        .insights {{
            background: #e7f3ff;
            border-left: 4px solid #2196F3;
            padding: 15px;
            margin-top: 15px;
            border-radius: 4px;
            font-size: 13px;
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}
        
        th {{
            background: #667eea;
            color: white;
            padding: 12px;
            text-align: left;
            font-weight: 600;
        }}
        
        td {{
            padding: 12px;
            border-bottom: 1px solid #dee2e6;
        }}
        
        tr:hover {{
            background: #f8f9fa;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 Consumer Feedback Analysis Report</h1>
            <p>Generated on {datetime.now().strftime("%B %d, %Y at %I:%M %p")}</p>
        </div>
        
        <div class="content">
            <!-- Executive Summary Section -->
            <div class="section">
                <h2>📈 Executive Summary</h2>
                <div class="stats-grid">
                    <div class="stat-card">
                        <div class="number">{summary_stats['total_feedback']}</div>
                        <div class="label">Total Feedback Items</div>
                    </div>
                    <div class="stat-card">
                        <div class="number">{summary_stats['high_priority_count']}</div>
                        <div class="label">High Priority Items</div>
                    </div>
                    <div class="stat-card">
                        <div class="number">{summary_stats['medium_priority_count']}</div>
                        <div class="label">Medium Priority Items</div>
                    </div>
                    <div class="stat-card">
                        <div class="number">{summary_stats['low_priority_count']}</div>
                        <div class="label">Low Priority Items</div>
                    </div>
                </div>
            </div>
            
            <!-- Sentiment Distribution -->
            <div class="section">
                <h2>😊 Sentiment Distribution</h2>
                <div class="sentiment-distribution">
"""

    for sentiment, count in summary_stats['sentiment_distribution'].items():
        sentiment_class = sentiment.lower()
        percentage = (count / summary_stats['total_feedback']) * 100
        html_content += f"""
                    <div class="sentiment-item {sentiment_class}">
                        <div>{sentiment.capitalize()}</div>
                        <div>{count} ({percentage:.1f}%)</div>
                    </div>
"""

    html_content += f"""
                </div>
            </div>
            
            <!-- Top Topics -->
            <div class="section">
                <h2>🏷️ Top Discussion Topics</h2>
                <div class="topics-list">
"""

    for topic, count in summary_stats['top_topics'][:10]:
        html_content += f'                    <div class="topic-tag">{topic} ({count})</div>\n'

    html_content += """
                </div>
            </div>
            
            <!-- Detailed Feedback Analysis -->
            <div class="section">
                <h2>📝 Detailed Feedback Analysis</h2>
                <table>
                    <thead>
                        <tr>
                            <th>Feedback</th>
                            <th>Sentiment</th>
                            <th>Priority</th>
                            <th>Topics</th>
                        </tr>
                    </thead>
                    <tbody>
"""

    for result in results:
        tags = result['extracted_tags']

        sentiment = None
        for key in ['main_sentiment', 'Main Sentiment', 'sentiment']:
            if key in tags:
                sentiment = tags[key]
                break

        priority = tags.get('priority_level', tags.get('Priority Level', 'N/A'))

        topics = None
        for key in ['topic_tags', 'Topic Tags', 'topics']:
            if key in tags:
                topics = tags[key]
                break
        topics_str = ", ".join(topics[:2]) if isinstance(topics, list) else str(topics)

        feedback_text = result['original_feedback'][:75]
        priority_class = f"priority-{priority.lower()}"

        html_content += f"""
                        <tr>
                            <td>{feedback_text}...</td>
                            <td>{sentiment.capitalize()}</td>
                            <td><span class="{priority_class}">{priority.capitalize()}</span></td>
                            <td>{topics_str}</td>
                        </tr>
"""

    html_content += """
                    </tbody>
                </table>
            </div>
            
            <!-- Key Recommendations -->
            <div class="section">
                <h2>💡 Key Recommendations</h2>
"""

    recommendations = summary_stats['top_recommendations']
    for idx, rec in enumerate(recommendations[:5], 1):
        html_content += f"""
                <div class="insights">
                    <strong>{idx}. {rec}</strong>
                </div>
"""

    html_content += f"""
            </div>
        </div>
        
        <div class="footer">
            <p>This report was generated using Claude LLM for Feedback Analysis | Generated: {datetime.now().isoformat()}</p>
        </div>
    </div>
</body>
</html>
"""

    with open(filename, 'w') as f:
        f.write(html_content)

    return filename


def generate_summary_stats(results: List[Dict]) -> Dict:
    """Generate comprehensive summary statistics."""

    sentiment_count = {}
    all_topics = {}
    all_recommendations = []
    priority_count = {'high': 0, 'medium': 0, 'low': 0}

    for result in results:
        tags = result['extracted_tags']

        # Count sentiment
        sentiment = None
        for key in ['main_sentiment', 'Main Sentiment', 'sentiment']:
            if key in tags:
                sentiment = tags[key]
                break

        if sentiment:
            sentiment_count[sentiment.lower()] = sentiment_count.get(sentiment.lower(), 0) + 1

        # Count topics
        topics = None
        for key in ['topic_tags', 'Topic Tags', 'topics']:
            if key in tags:
                topics = tags[key]
                break

        if topics:
            if isinstance(topics, list):
                for topic in topics:
                    all_topics[topic] = all_topics.get(topic, 0) + 1

        # Count priority
        priority = tags.get('priority_level', tags.get('Priority Level', 'low')).lower()
        if priority in priority_count:
            priority_count[priority] += 1

        # Collect recommendations
        insights = tags.get('actionable_insights', tags.get('Actionable Insights', []))
        if isinstance(insights, list):
            for insight in insights[:2]:
                if isinstance(insight, dict) and 'recommendation' in insight:
                    all_recommendations.append(insight['recommendation'])
                elif isinstance(insight, str):
                    all_recommendations.append(insight)

    return {
        'total_feedback': len(results),
        'sentiment_distribution': sentiment_count,
        'top_topics': sorted(all_topics.items(), key=lambda x: x[1], reverse=True),
        'high_priority_count': priority_count['high'],
        'medium_priority_count': priority_count['medium'],
        'low_priority_count': priority_count['low'],
        'top_recommendations': all_recommendations[:10]
    }


def main():
    """Main execution function"""

    # Get Databricks configuration from environment variables
    profile = get_env_variable("DATABRICKS_PROFILE", default="DEFAULT")
    workspace_url, databricks_token = read_databricks_config(profile)
    model_name = get_llm_model_name()

    # Initialize OpenAI client
    client = OpenAI(
        api_key=databricks_token,
        base_url=f"{workspace_url}/serving-endpoints"
    )

    print("\n" + "=" * 100)
    print("CONSUMER FEEDBACK ANALYSIS - REPORT GENERATION")
    print("=" * 100)

    # Sample feedback data
    sample_feedback = [
        "The product quality is excellent but the shipping took way too long. I ordered it 3 weeks ago and it just arrived today.",
        "Terrible customer service! Called 5 times and no one answered. The product itself is fine though.",
        "Amazing experience overall! Fast shipping, great packaging, and the product exceeded my expectations.",
        "The price is too high compared to competitors. Quality is okay but not worth the cost.",
        "Good value for money. A few minor defects but customer support was very helpful in resolving them.",
    ]

    print("\n📋 Processing feedback data...")
    results = process_feedback_data(sample_feedback, client, model_name)

    # Generate reports
    print("\n📄 Generating reports...")

    json_report = generate_json_report(results)
    print(f"✅ JSON Report: {json_report}")

    csv_report = generate_csv_report(results)
    print(f"✅ CSV Report: {csv_report}")

    html_report = generate_html_report(results)
    print(f"✅ HTML Report: {html_report}")

    print("\n" + "=" * 100)
    print("✨ REPORTS GENERATED SUCCESSFULLY")
    print("=" * 100)
    print(f"\n📁 All reports saved in the 'reports' directory")
    print(f"\n📊 Report Summary:")
    summary = generate_summary_stats(results)
    print(f"   - Total Feedback Processed: {summary['total_feedback']}")
    print(f"   - High Priority Items: {summary['high_priority_count']}")
    print(f"   - Medium Priority Items: {summary['medium_priority_count']}")
    print(f"   - Low Priority Items: {summary['low_priority_count']}")
    print(f"\n🎯 Share the HTML report with stakeholders for best visualization!")


if __name__ == "__main__":
    main()

