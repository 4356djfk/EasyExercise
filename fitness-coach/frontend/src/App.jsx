import { useChat } from './hooks/useChat';
import ChatContainer from './components/ChatContainer';
import Toolbar from './components/Toolbar';
import styles from './App.module.css';

export default function App() {
  const {
    messages, isLoading, error,
    submitProfile, sendMessage, reset,
  } = useChat();

  return (
    <div className={styles.app}>
      <aside className={styles.sidebar}>
        <Toolbar onReset={reset} />
      </aside>

      <main className={styles.main}>
        <ChatContainer
          messages={messages}
          isLoading={isLoading}
          error={error}
          onSend={sendMessage}
          onSubmitProfile={submitProfile}
        />
      </main>
    </div>
  );
}
