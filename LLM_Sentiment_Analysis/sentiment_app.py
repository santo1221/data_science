import streamlit as st
import pandas as pd
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

# Define structured output format
class SentimentResult(BaseModel):
    sentiment: str = Field(
        description="Sentiment classification: strictly 'Positive', 'Negative', or 'Neutral'"
    )
    explanation: str = Field(
        description="A brief reason for considering the final sentiment"
    )

st.set_page_config(
    page_title="Customer Feedback Sentiment Analyzer",
    page_icon="📊",
    layout="wide"
)

# Top Header & Sentiment Visuals Section
header_col1, header_col2 = st.columns([2, 1])

with header_col1:
    st.title("Customer Feedback Sentiment Analyzer")
    st.write("Analyze individual comments or upload a CSV file for batch processing using LLM.")

with header_col2:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(
            "https://fonts.gstatic.com/s/e/notoemoji/latest/1f60a/512.png",
            width=65,
            caption="Positive"
        )
    with c2:
        st.image(
            "https://fonts.gstatic.com/s/e/notoemoji/latest/1f610/512.png",
            width=65,
            caption="Neutral"
        )
    with c3:
        st.image(
            "https://fonts.gstatic.com/s/e/notoemoji/latest/1f61e/512.png",
            width=65,
            caption="Negative"
        )

st.divider()

# Sidebar configuration
with st.sidebar:
    st.header("Configuration")
    groq_api_key = st.text_input("Enter Groq API Key", type="password")
    model_name = st.selectbox(
        "Select Model",
        ["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        index=0
    )

# Prompt and chain setup helper
def get_analysis_chain(api_key: str, model: str):
    llm = ChatGroq(temperature=0.0, groq_api_key=api_key, model_name=model)
    parser = JsonOutputParser(pydantic_object=SentimentResult)
    prompt_template = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert NLP sentiment analyzer. Analyze the sentiment of the provided "
            "customer feedback. Classify the sentiment strictly as 'Positive', 'Negative', or 'Neutral'. "
            "Provide a brief, concise explanation for your decision.\n\n"
            "{format_instructions}"
        ),
        ("human", "Input customer comment: \"{text}\"")
    ])
    return prompt_template | llm | parser, parser

tab1, tab2 = st.tabs(["Single Feedback", "Batch CSV Processing"])

# TAB 1: Single comment analysis
with tab1:
    feedback_input = st.text_area(
        "Customer Feedback / Comment:",
        placeholder="e.g., This product is very good.",
        height=100
    )

    if st.button("Analyze Single Comment", type="primary"):
        if not groq_api_key:
            st.error("Please provide a valid Groq API Key in the sidebar.")
        elif not feedback_input.strip():
            st.warning("Please enter a customer comment before analyzing.")
        else:
            try:
                with st.spinner("Analyzing sentiment..."):
                    chain, parser = get_analysis_chain(groq_api_key, model_name)
                    result = chain.invoke({
                        "text": feedback_input,
                        "format_instructions": parser.get_format_instructions()
                    })

                    sentiment = result.get("sentiment", "Neutral")
                    explanation = result.get("explanation", "")

                    if sentiment == "Positive":
                        st.success(f"**Sentiment:** {sentiment}")
                    elif sentiment == "Negative":
                        st.error(f"**Sentiment:** {sentiment}")
                    else:
                        st.info(f"**Sentiment:** {sentiment}")

                    st.markdown(f"**Explanation:** {explanation}")
            except Exception as e:
                st.error(f"Error during analysis: {e}")

# TAB 2: Batch CSV processing
with tab2:
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("### Data Preview", df.head(3))

        column_to_analyze = st.selectbox(
            "Select the column containing the feedback/comments:",
            options=df.columns.tolist()
        )

        if st.button("Start Batch Analysis", type="primary"):
            if not groq_api_key:
                st.error("Please provide a valid Groq API Key in the sidebar.")
            else:
                chain, parser = get_analysis_chain(groq_api_key, model_name)
                format_instructions = parser.get_format_instructions()

                sentiments = []
                explanations = []

                # Prepare UI progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                total_rows = len(df)

                for idx, row in df.iterrows():
                    comment = str(row[column_to_analyze]).strip()
                    
                    if not comment or comment.lower() == "nan":
                        sentiments.append("Neutral")
                        explanations.append("Empty or missing comment.")
                    else:
                        try:
                            res = chain.invoke({
                                "text": comment,
                                "format_instructions": format_instructions
                            })
                            sentiments.append(res.get("sentiment", "Neutral"))
                            explanations.append(res.get("explanation", ""))
                        except Exception as e:
                            sentiments.append("Error")
                            explanations.append(f"Failed to parse: {str(e)}")

                    progress_bar.progress((idx + 1) / total_rows)
                    status_text.text(f"Processed {idx + 1} of {total_rows} comments...")

                status_text.success("Batch analysis complete!")

                # Append results back to DataFrame
                df["Sentiment"] = sentiments
                df["Explanation"] = explanations

                # Display summary metrics
                col1, col2, col3 = st.columns(3)
                col1.metric("Positive", (df["Sentiment"] == "Positive").sum())
                col2.metric("Negative", (df["Sentiment"] == "Negative").sum())
                col3.metric("Neutral", (df["Sentiment"] == "Neutral").sum())

                st.write("### Results", df)

                # Download processed CSV
                csv_data = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Analyzed CSV",
                    data=csv_data,
                    file_name="sentiment_analysis_results.csv",
                    mime="text/csv"
                )