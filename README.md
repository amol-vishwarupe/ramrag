# 📄 PDF RAG Chat Application

A Streamlit web application that enables conversational interaction with PDF documents using OpenAI's language models and LangChain for Retrieval-Augmented Generation (RAG).

## Features

- 📤 **Upload multiple PDFs** - Load and process multiple PDF files
- 🔍 **Semantic Search** - Uses embeddings to find relevant document chunks
- 💬 **Chat Interface** - Interactive conversation with your documents
- 🤖 **OpenAI Integration** - Leverages GPT models for intelligent responses
- 📊 **Source Attribution** - Shows which documents were used to answer questions
- 💾 **Session State** - Maintains chat history within a session

## Tech Stack

- **Frontend**: Streamlit
- **LLM**: OpenAI (GPT-3.5-turbo or GPT-4)
- **Embeddings**: OpenAI Embeddings
- **Vector Store**: FAISS
- **Document Processing**: LangChain, PyPDF
- **Language**: Python 3.8+

## Prerequisites

- Python 3.8 or higher
- OpenAI API key (get one from [OpenAI Platform](https://platform.openai.com))

## Installation

### 1. Clone or download the project

```bash
cd pdf_rag
```

### 2. Create and activate a virtual environment

**On Windows:**
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On macOS/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:

```
OPENAI_API_KEY=sk-your-api-key-here
OPENAI_MODEL=gpt-3.5-turbo
EMBEDDING_MODEL=text-embedding-3-small
```

## Usage

### Run the application

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

### Using the Application

1. **Upload PDFs**: 
   - Click on "Upload PDFs" in the sidebar
   - Select one or more PDF files
   - Click "Load PDFs" to process them

2. **Chat with Documents**:
   - Type your questions in the chat input box
   - The app will search relevant content and provide answers
   - View sources used for each answer

3. **Manage Sessions**:
   - Clear chat history using the "Clear Chat History" button
   - Load new documents to replace the current ones

## Project Structure

```
pdf_rag/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── .env.example          # Example environment variables
├── .streamlit/
│   └── config.toml       # Streamlit configuration
├── src/
│   ├── __init__.py
│   ├── pdf_loader.py     # PDF loading and text chunking
│   ├── embeddings.py     # Vector store and embeddings
│   └── rag.py            # RAG pipeline implementation
└── data/                 # Store for cached data (optional)
```

## File Descriptions

- **app.py**: Main Streamlit application with UI and chat interface
- **src/pdf_loader.py**: Handles PDF reading and text chunking
- **src/embeddings.py**: Manages FAISS vector store for semantic search
- **src/rag.py**: Core RAG pipeline combining retrieval and generation

## Configuration

### Environment Variables

- `OPENAI_API_KEY`: Your OpenAI API key (required)
- `OPENAI_MODEL`: Model to use (default: gpt-3.5-turbo)
- `EMBEDDING_MODEL`: Embedding model (default: text-embedding-3-small)

### Streamlit Configuration

Edit `.streamlit/config.toml` to customize:
- Color theme
- Font settings
- Error detail levels

## API Costs

This application uses OpenAI's APIs:
- **Chat Completions API**: ~$0.0015 per 1K tokens (GPT-3.5-turbo)
- **Embeddings API**: ~$0.00002 per 1K tokens (text-embedding-3-small)

## Troubleshooting

### "OpenAI API key not found"
- Ensure `.env` file exists in the project root
- Verify OPENAI_API_KEY is set correctly
- Restart the Streamlit app

### "ModuleNotFoundError"
- Activate virtual environment: `.\venv\Scripts\Activate.ps1`
- Reinstall dependencies: `pip install -r requirements.txt`

### "Slow response times"
- Reduce the number of context chunks (adjust slider in sidebar)
- Use gpt-3.5-turbo instead of gpt-4 for faster responses
- Check OpenAI API status at [status.openai.com](https://status.openai.com)

### PDF not loading correctly
- Ensure PDF is not password-protected
- Try with a different PDF to verify the application works
- Check PDF file size (very large files may take longer)

## Performance Tips

1. **Optimize chunk size**: Balance between context and cost
2. **Use smaller models**: gpt-3.5-turbo is faster and cheaper
3. **Batch operations**: Load all PDFs at once rather than incrementally
4. **Index caching**: The app maintains the vector index in memory during a session

## Security Considerations

- Never commit `.env` file to version control
- Keep your OpenAI API key private
- Consider using environment-specific configurations for production
- Validate user inputs in production deployments

## Future Enhancements

- [ ] Support for more document formats (DOCX, TXT, etc.)
- [ ] Persistent vector store across sessions
- [ ] User authentication and multi-user support
- [ ] Advanced filtering and metadata search
- [ ] Document summarization features
- [ ] Custom prompt templates
- [ ] Export conversation history
- [ ] Image extraction from PDFs

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## Support

For issues and questions:
- Check the troubleshooting section above
- Review OpenAI API documentation: https://platform.openai.com/docs
- Check LangChain documentation: https://docs.langchain.com
