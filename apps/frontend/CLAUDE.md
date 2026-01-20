# CLAUDE.md

## Component Guidelines

### Keep Components Small
- Components should have a single responsibility
- Extract subcomponents when a component exceeds ~100 lines
- Prefer composition over complex conditional rendering

### Group Component Logic Together
- Place all `useState` hooks at the top of the component
- Group all `useEffect` hooks immediately after state declarations
- Keep related state and effects close to each other

```tsx
// Good
function MyComponent() {
  // State
  const [value, setValue] = useState('');
  const [isLoading, setIsLoading] = useState(false);

  // Effects
  useEffect(() => {
    // fetch data
  }, []);

  useEffect(() => {
    // handle value change
  }, [value]);

  // Handlers
  const handleChange = () => { ... };

  // Render
  return <div>...</div>;
}
```
