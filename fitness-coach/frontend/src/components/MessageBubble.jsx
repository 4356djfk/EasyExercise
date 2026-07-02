import ProfileForm from './ProfileForm';
import PlanCard from './PlanCard';
import { getDisplayName } from '../utils/names';
import { renderMarkdown } from '../utils/markdown';
import styles from './MessageBubble.module.css';

function SuggestionCard({ ex }) {
  const displayName = getDisplayName(ex.name);
  return (
    <div className={styles.suggestionCard}>
      <div className={styles.suggestionHeader}>
        <span className={styles.suggestionDisplayName}>{displayName}</span>
        <span className={styles.suggestionEngName}>{ex.name}</span>
      </div>
      {ex.images && ex.images.length > 0 && (
        <div className={styles.suggestionImages}>
          {ex.images.map((src, i) => (
            <img key={i} className={styles.suggestionImg} src={src} alt={`${displayName} ${i + 1}`} loading="lazy" />
          ))}
        </div>
      )}
    </div>
  );
}

export default function MessageBubble({ message, onSubmitProfile }) {
  const { role, type, content } = message;

  if (type === 'form') {
    return (
      <div className={`${styles.bubble} ${styles.bot} ${styles.formBubble}`}>
        <p className={styles.greeting}>你好！我是你的智能健身教练。请先填写你的身体状况，我来为你定制训练计划。</p>
        <ProfileForm onSubmit={onSubmitProfile} />
      </div>
    );
  }

  if (type === 'plan') {
    return (
      <div className={`${styles.bubble} ${styles.bot} ${styles.planBubble}`}>
        <PlanCard data={content} />
      </div>
    );
  }

  if (type === 'suggestions') {
    return (
      <div className={`${styles.bubble} ${styles.bot} ${styles.suggestionsBubble}`}>
        <div className={styles.suggestionsGrid}>
          {content.map((ex, i) => (
            <SuggestionCard key={i} ex={ex} />
          ))}
        </div>
      </div>
    );
  }

  const isBot = role === 'assistant';

  if (!isBot || type !== 'text') {
    return (
      <div className={`${styles.bubble} ${isBot ? styles.bot : styles.user}`}>
        {content}
      </div>
    );
  }

  return (
    <div
      className={`${styles.bubble} ${styles.bot} ${styles.markdown}`}
      dangerouslySetInnerHTML={{ __html: renderMarkdown(content) }}
    />
  );
}
