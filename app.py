import chainlit as cl
from agent import Agent
import os # Added for os.path.exists and os.path.join

@cl.on_chat_start
async def start():
    agent = Agent()
    
    msg = cl.Message(content="Starting agent...")
    await msg.send()
    
    # Run blocking agent startup in thread
    await cl.make_async(agent.start_chat)(force_reupload=False)
    
    cl.user_session.set("agent", agent)
    
    # Send welcome message with re-upload action
    actions = [
        cl.Action(name="reupload", value="reupload", label="🔄 Re-upload Files", payload={})
    ]
    await cl.Message(
        content="Agent ready! Ask questions about your documents.\n\n💡 Tip: Click the button below to force re-upload files if you've updated them.",
        actions=actions
    ).send()
    
    msg.content = "Initialization complete."
    await msg.update()

@cl.action_callback("reupload")
async def on_reupload(action: cl.Action):
    agent = cl.user_session.get("agent")
    
    msg = cl.Message(content="Re-uploading files...")
    await msg.send()
    
    # Re-upload with force flag
    await cl.make_async(agent.start_chat)(force_reupload=True)
    
    msg.content = "✅ Files re-uploaded successfully!"
    await msg.update()

@cl.on_message
async def main(message: cl.Message):
    agent = cl.user_session.get("agent")
    
    async with cl.Step(name="Agent Thinking") as step:
        step.input = message.content
        response_data = await cl.make_async(agent.send_message)(message.content)
        step.output = str(response_data)

    # Extract answer and citations from structured response
    answer_text = response_data.get("answer", "")
    citations = response_data.get("citations", [])
    
    # Debug: print citations to see what we're getting
    print(f"DEBUG: Received {len(citations)} citations")
    for c in citations:
        print(f"  Citation {c.get('id')}: {c.get('filename')} - {c.get('snippet', '')[:50]}...")
    
    # Create citation elements
    source_elements = []
    
    for citation in citations:
        citation_id = citation.get("id")
        filename = citation.get("filename", "Unknown")
        snippet = citation.get("snippet", "")
        
        # Create clickable element
        element_name = f"Source {citation_id}"
        source_elements.append(
            cl.Text(
                name=element_name,
                content=f"**From: {filename}**\n\n{snippet}",
                display="side"
            )
        )
        
        # Replace [1] with [Source 1] to make it clickable
        answer_text = answer_text.replace(f"[{citation_id}]", f"[{element_name}]")
    
    await cl.Message(content=answer_text, elements=source_elements).send()
